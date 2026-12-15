"""Focused checks for prefix boundaries and auditable model input."""
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from tracker import Observation, Tracker
from video_to_read import Calibration, ROLES, SCHEMA, make_snapshot, open_prefix, project


class BoundedCapture:
    def __init__(self, cutoff, fps=30.0):
        self.index = 0
        self.cutoff = cutoff
        self.fps = fps

    def isOpened(self):
        return True

    def get(self, _):
        return self.fps

    def read(self):
        if self.index > self.cutoff:
            raise AssertionError("Application attempted to read past its cutoff")
        frame = self.index
        self.index += 1
        return True, frame

    def grab(self):
        return self.read()[0]

    def release(self):
        pass


class VisionCase(unittest.TestCase):
    def test_default_history_satisfies_browser_at_25_fps(self):
        capture = BoundedCapture(25, fps=25.0)
        with patch("video_to_read.cv2.VideoCapture", return_value=capture):
            with open_prefix(Path("unused.mp4"), 8, 25, None) as (fps, prior, _):
                self.assertEqual(prior, 12)
                self.assertGreaterEqual((25 - prior) / fps, 0.50)

    def test_exact_prefix(self):
        capture = BoundedCapture(25)
        with patch("video_to_read.cv2.VideoCapture", return_value=capture):
            with open_prefix(Path("unused.mp4"), 8, 25, 15) as (fps, prior, prefix):
                self.assertEqual((fps, prior), (30.0, 10))
                self.assertEqual(list(prefix), [(i, i) for i in range(8, 26)])
        self.assertEqual(capture.index, 26)

    def test_camera_map_holds_forward(self):
        one = {"frame": 10, "imagePoints": [[0, 0], [94, 0], [94, 50], [0, 50]],
               "courtPoints": [[0, 0], [94, 0], [94, 50], [0, 50]]}
        two = deepcopy(one)
        two["frame"] = 25
        two["imagePoints"] = [[x+5, y] for x, y in one["imagePoints"]]
        config = {"keyframes": [one, two]}
        conversion = Calibration(config, cutoff=25)
        self.assertIsNone(conversion.matrix_for(9)[1])
        self.assertEqual(conversion.matrix_for(24)[0], 10)
        self.assertEqual(conversion.matrix_for(25)[0], 25)
        np.testing.assert_allclose(project(conversion.matrix_for(24)[1], [30, 10]), [30, 10])
        np.testing.assert_allclose(project(conversion.matrix_for(25)[1], [30, 10]), [25, 10])
        with self.assertRaisesRegex(ValueError, "after the cutoff"):
            Calibration(config, cutoff=24)

    def test_tracker_only_reports_current_observations(self):
        tracker = Tracker(0.4)
        detected = Observation(np.array([0.3, 0.4, 0.05, 0.13]), 0.9, None, None, "A")
        self.assertEqual([t.id for t in tracker.update([detected], 0)], [1])
        self.assertEqual(tracker.update([], 0.1), [])
        self.assertEqual([t.id for t in tracker.update([detected], 0.2)], [1])

    def fixture(self):
        def frame(index):
            return {"frame": index, "calibrationFrame": index, "imageToCourt": np.eye(3).tolist(),
                    "players": [{"id": i, "imageFoot": [i*3, i*2], "observed": True}
                                for i in range(1, 11)]}

        data = {"schema": SCHEMA, "imageSize": [94, 50], "fps": 30, "startFrame": 0,
                "priorFrame": 10, "cutFrame": 25, "frames": [frame(10), frame(25)]}
        roles = {"handler": "H", "roles": {role: i for i, role in enumerate(ROLES, 1)}}
        return data, roles

    def test_complete_observations_and_human_evidence(self):
        data, roles = self.fixture()
        data["frames"][0]["players"].pop()
        with self.assertRaisesRegex(ValueError, "no detection"):
            make_snapshot(data, roles)
        roles["frameOverrides"] = {"10": {"X5": {"imageFoot": [42, 32]}}}
        case, evidence = make_snapshot(data, roles)
        self.assertEqual([f["t"] for f in case["frames"]], [-0.5, 0])
        self.assertEqual(case["frames"][0]["players"]["X5"], [42, 32])
        self.assertEqual(evidence["10"]["X5"]["source"], "human-marked")
        self.assertEqual(evidence["25"]["X5"]["source"], "yolo-observation")

    def test_reject_future_records_or_duplicate_ids(self):
        data, roles = self.fixture()
        invalid = deepcopy(data)
        invalid["frames"].append({"frame": 26})
        with self.assertRaisesRegex(ValueError, "confined to the prefix"):
            make_snapshot(invalid, roles)
        invalid = deepcopy(data)
        invalid["frames"][0]["calibrationFrame"] = 25
        with self.assertRaisesRegex(ValueError, "future calibration"):
            make_snapshot(invalid, roles)
        invalid = deepcopy(roles)
        invalid["roles"]["A"] = roles["roles"]["H"]
        with self.assertRaisesRegex(ValueError, "multiple roles"):
            make_snapshot(data, invalid)


if __name__ == "__main__":
    unittest.main()
