"""Causality and integration checks for the READ motion inference entry point."""
from dataclasses import fields, replace
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from predict_motion import TOTAL_FEATURES, features_at_cutoff, predict
from dynamics import FEATURE_NAMES, augment
import forecast as f
from forecast_tracking import Game, load


def synthetic_game():
    n = 112
    time = np.arange(n) / 25
    ids = np.tile(np.arange(100, 110, dtype=np.int32), (n, 1))
    teams = np.tile(np.repeat([0, 1], 5), (n, 1))
    lineup = np.array([
        [20, 10], [20, 15], [25, 23], [29, 12], [31, 24],
        [24, 10], [28, 15], [25, 30], [30, 18], [34, 17],
    ], dtype=np.float32)
    positions = np.broadcast_to(lineup, (n, 10, 2)).copy()
    positions[:, 5, 0] -= time
    ball = np.column_stack((positions[:, 0], np.full(n, 4, dtype=np.float32)))
    # Rebound for this bounce is first observed in frame 61.
    ball[59:63, 2] = [3, 1.5, 3, 4]
    return Game(
        "synthetic", "", {100: {"name": "Test Handler"}}, time,
        np.ones(n, dtype=int), 720 - time, 24 - time, ids, positions, ball,
        teams, np.ones(n, dtype=int), np.zeros(n, dtype=int),
        np.ones(n, dtype=bool),
    )


def altered_future(game, frame, truncate=False):
    """Create a prefix or corrupt all non-time values strictly after frame."""
    new_fields = {}
    for descriptor in fields(game):
        value = getattr(game, descriptor.name)
        if not isinstance(value, np.ndarray):
            continue
        if truncate:
            new_fields[descriptor.name] = value[:frame + 1]
        else:
            values = value.copy()
            if descriptor.name != "time":
                values[frame + 1:] = 0
            new_fields[descriptor.name] = values
    return replace(game, **new_fields)


def synthetic_weights():
    matrix = np.zeros((TOTAL_FEATURES, len(f.LABELS)))
    matrix[93 + FEATURE_NAMES.index("ball_height"), f.LABELS.index("pass")] = 1
    return {
        "mean": [0] * TOTAL_FEATURES,
        "spread": [1] * TOTAL_FEATURES,
        "layers": [{"weight": matrix.tolist(), "bias": [0] * len(f.LABELS)}],
        "labels": list(f.LABELS),
    }


class MotionTests(unittest.TestCase):
    def test_future_replacement_and_prefix_invariance(self):
        game = synthetic_game()
        weights = synthetic_weights()
        for frame in (25, 60, 83, 106):
            cutoff = game.time[frame]
            expected = features_at_cutoff(game, cutoff)
            forecast = predict(game, cutoff, weights)
            for truncate in (False, True):
                altered = altered_future(game, frame, truncate)
                np.testing.assert_array_equal(expected, features_at_cutoff(altered, cutoff))
                self.assertEqual(forecast, predict(altered, cutoff, weights))

    def test_bounce_requires_rebound_before_cutoff(self):
        game = synthetic_game()
        bounce = 93 + FEATURE_NAMES.index("ball_bounces_1200ms")
        self.assertEqual(features_at_cutoff(game, game.time[60])[bounce], 0)
        self.assertEqual(features_at_cutoff(game, game.time[61])[bounce], 1)

    def test_segment_boundary_blocks_preceding_history(self):
        game = synthetic_game()
        game.segment[50:] = 2
        with self.assertRaisesRegex(ValueError, "uninterrupted tracking history"):
            features_at_cutoff(game, game.time[60])

    def test_prediction_is_from_last_frame_not_after_cutoff(self):
        game = synthetic_game()
        weights = synthetic_weights()
        cutoff = game.time[60] + .019
        features = features_at_cutoff(game, cutoff)
        self.assertEqual(features.shape, (150,))
        self.assertEqual(features.dtype, np.float32)
        forecast = predict(game, cutoff, weights)
        self.assertEqual(forecast["inputEndFrame"], 60)
        self.assertEqual(forecast["inputEndTime"], game.time[60])
        self.assertEqual(forecast["handler"], "100")
        self.assertEqual(forecast["prediction"], "pass")
        np.testing.assert_array_equal(
            list(forecast["probabilities"].values()), f.encoded(weights, features[None, :])[0]
        )
        self.assertNotEqual(
            forecast["probabilities"], predict(game, game.time[61], weights)["probabilities"]
        )

    def test_incompatible_weights_fail(self):
        legacy = synthetic_weights()
        legacy["mean"] = [0] * 93
        with self.assertRaisesRegex(ValueError, "150 finite values"):
            predict(synthetic_game(), 2.4, legacy)

    def test_no_live_frame_or_handler_errors(self):
        game = synthetic_game()
        game.live[60] = False
        with self.assertRaisesRegex(ValueError, "no live tracking observation"):
            features_at_cutoff(game, game.time[60])
        game.live[60] = True
        game.owner[56:61] = -1
        with self.assertRaisesRegex(ValueError, "cannot establish a ball handler"):
            features_at_cutoff(game, game.time[60])

    def test_pilot_feature_and_npz_cli_parity(self):
        default = HERE.parent / "data" / "tracking" / "0021500431.npz"
        cache = Path(os.environ.get("READ_MOTION_TEST_NPZ", str(default)))
        if not cache.is_file():
            self.skipTest("Set READ_MOTION_TEST_NPZ to the 0021500431 Game cache.")
        game = load(cache, cached=cache)
        geometry, rows, _ = f.sample_game(game, [])
        for at in (0, len(rows)//2, len(rows)-1):
            row = rows[at:at+1]
            cutoff = game.time[row[0, 0]]
            expected = np.concatenate((geometry[at], augment(game, row)[0]))
            np.testing.assert_array_equal(expected, features_at_cutoff(game, cutoff))

        frame = rows[len(rows)//2, 0]
        weights = synthetic_weights()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "weights.json"
            path.write_text(json.dumps(weights), encoding="utf-8")
            snapshot = Path(directory) / "snapshot.json"
            result = subprocess.run(
                [sys.executable, "-m", "predict_motion", "--game", str(cache), "--cutoff",
                 str(game.time[frame]), "--weights", str(path), "--export", str(snapshot)],
                cwd=Path(sys.modules["predict_motion"].__file__).resolve().parent,
                capture_output=True, text=True, check=True,
            )
            data = json.loads(snapshot.read_text())
            self.assertNotIn("prediction", data)
            self.assertEqual(data["schema"], "read-motion-v2")
            np.testing.assert_array_equal(data["features"], features_at_cutoff(game, game.time[frame]))
        self.assertEqual(json.loads(result.stdout), predict(game, game.time[frame], weights))


if __name__ == "__main__":
    unittest.main()
