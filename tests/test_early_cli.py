import contextlib
from hashlib import sha256
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from test_motion import synthetic_game, synthetic_weights

from predict_motion import main


class EarlyCliTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        directory = Path(scratch.name)
        self.weights_path = directory / "weights.json"
        self.settings_path = directory / "early-settings.json"
        self.weights = synthetic_weights()
        self.weights.update(features="motion", mix={"alpha": 0, "offset": [0] * 5, "trees": []})
        self.weights_path.write_text(json.dumps(self.weights), encoding="utf-8")
        self.settings = {
            "weightsSHA256": sha256(self.weights_path.read_bytes()).hexdigest(),
            "alpha": 0,
            "offset": [10, 0, 0, 0, 0],
        }

    def cli(self, early=True):
        args = ["--game", "synthetic.json", "--cutoff", "2.4", "--weights", str(self.weights_path)]
        if early:
            self.settings_path.write_text(json.dumps(self.settings), encoding="utf-8")
            args += ["--early-settings", str(self.settings_path)]
        with patch("predict_motion.load_game", return_value=synthetic_game()):
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                main(args)
        return json.loads(stdout.getvalue())

    def assert_cli_error(self, message):
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            with self.assertRaises(SystemExit) as raised:
                self.cli()
        self.assertEqual(raised.exception.code, 2)
        self.assertIn(message, stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())

    def test_early_mode_changes_forecast(self):
        baseline = self.cli(early=False)
        adjusted = self.cli()
        self.assertEqual(baseline["prediction"], "pass")
        self.assertEqual(adjusted["prediction"], "other")
        self.assertEqual(baseline["inputEndFrame"], adjusted["inputEndFrame"])

    def test_settings_hash_must_match_exact_bytes(self):
        with self.weights_path.open("a", encoding="utf-8") as weights:
            weights.write("\n")
        self.assert_cli_error("weightsSHA256 does not match")

    def test_alpha_and_offset_are_validated(self):
        valid = self.settings.copy()
        for alpha in (-.01, 1.01, float("nan"), "0.5", True):
            with self.subTest(alpha=alpha):
                self.settings = dict(valid, alpha=alpha)
                self.assert_cli_error("alpha must be a number between 0 and 1")
        for offset in ([0] * 4, [0] * 4 + [float("inf")], [0] * 4 + [False]):
            with self.subTest(offset=offset):
                self.settings = dict(valid, offset=offset)
                self.assert_cli_error("offset must contain five finite numbers")

    def test_settings_require_hybrid_motion_model(self):
        self.weights.pop("mix")
        self.weights_path.write_text(json.dumps(self.weights), encoding="utf-8")
        self.settings["weightsSHA256"] = sha256(self.weights_path.read_bytes()).hexdigest()
        self.assert_cli_error("Early settings require hybrid-motion weights")


if __name__ == "__main__":
    unittest.main()
