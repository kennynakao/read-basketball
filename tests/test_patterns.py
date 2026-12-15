"""Regression checks for the tactical pattern forecast."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from patterns import LABELS, fit, opposite, prediction, report


class PatternTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(9)
        cls.model = fit(rng.normal(size=(60,93)),np.repeat(np.arange(len(LABELS)),10),.58,12)
        players = {f"P{i}":[13+i,12+2*i] for i in range(10)}
        earlier = {p:[x+1,y] for p,(x,y) in players.items()}
        cls.document = {
            "offense":[f"P{i}" for i in range(5)],
            "defense":[f"P{i}" for i in range(5,10)],
            "handler":"P1", "cutoffTime":0,
            "frames":[{"t":-.52,"players":earlier},{"t":0,"players":players}]
        }

    def test_future_frames_are_ignored(self):
        original = prediction(self.document, self.model)
        future = {"t":.04,"handler":"unknown","players":{}}
        changed = {**self.document,"frames":[*self.document["frames"],future]}
        self.assertEqual(prediction(changed,self.model),original)
        self.assertAlmostEqual(sum(original["probabilities"].values()),1)

    def test_history_is_required(self):
        last = self.document["frames"][-1]
        with self.assertRaises(ValueError):
            prediction({**self.document,"frames":[last]},self.model)

    def test_reversal_wing_bands(self):
        self.assertTrue(opposite(14,35))
        self.assertTrue(opposite(36,15))
        self.assertFalse(opposite(17,33))
        self.assertFalse(opposite(22,42))

    def test_zero_calls_have_zero_recall_on_supported_class(self):
        result = report(np.asarray([0,0,1]),np.asarray([0,0,0]))
        self.assertEqual(result["classes"]["handoff"]["recall"],0)
        self.assertIsNone(result["classes"]["handoff"]["precision"])
        self.assertEqual(result["classes"]["handoff"]["f1"],0)
        json.dumps(result,allow_nan=False)


if __name__ == "__main__":
    unittest.main()
