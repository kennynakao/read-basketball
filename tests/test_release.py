"""Recompute accuracy and ensure all release splits and weights are internally consistent."""
from pathlib import Path
import hashlib, json, csv, gzip, unittest
from collections import Counter

ROOT=Path(__file__).resolve().parents[1]
FILES=ROOT/'reports'
def read(name):
    return json.loads((FILES/name).read_text())
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

class Release(unittest.TestCase):
    def test_actions(self):
        m=read("cloud.json")
        self.assertEqual(m["sha256"],digest(FILES/"cloud-weights.json"))
        self.assertTrue(set(m["trainingGames"]).isdisjoint(m["holdoutGames"]))
        self.assertEqual(len(m["holdoutGames"]),12)
        with gzip.open(FILES/"cloud-log.csv.gz","rt") as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(set(m["holdoutGames"]),{r["game"] for r in rows})
        self.assertEqual(m["pooled"]["samples"],len(rows))
        self.assertAlmostEqual(sum(r["forecast"]==r["outcome"] for r in rows)/len(rows),m["pooled"]["accuracy"])

    def test_patterns(self):
        m=read("tactic.json")
        self.assertEqual(m["fittedSha256"],digest(FILES/"tactic-weights.json"))
        self.assertTrue(set(m["training"]).isdisjoint(m["holdout"]["games"]))
        with gzip.open(FILES/"tactic-predictions.jsonl.gz","rt") as f:
            rows=list(map(json.loads,f))
        a=m["holdout"]["aggregate"]
        self.assertEqual(len(rows),a["samples"])
        self.assertEqual(set(m["holdout"]["games"]),{r["gameId"] for r in rows})
        self.assertAlmostEqual(sum(r["prediction"]==r["truth"] for r in rows)/len(rows),a["accuracy"])
        named=[r for r in rows if r["prediction"]!="other"]
        self.assertEqual((len(named),sum(r["correct"] for r in named)),(1197,186))
        self.assertTrue(all(0<r["eventLeadSeconds"]<=1.5 for r in rows if r["eventLeadSeconds"] is not None))

    def test_video(self):
        m=read("video.json")
        self.assertEqual(m["provenance"]["scriptSha256"],digest(ROOT/"src/video_pretrain.py"))
        self.assertEqual(len(m["videos"]),288)
        self.assertEqual(len({v["sha256"] for v in m["videos"]}),288)
        games=[g for split in m["splits"].values() for g in split["games"]]
        self.assertEqual(len(set(games)),len(games))
        rows=[p for p in m["predictions"] if p["split"]=="test"]
        self.assertEqual(sum(r["prediction"]==r["label"] for r in rows),26)
