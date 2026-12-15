"""Verify the second run against all three game slates."""
from pathlib import Path
import unittest,sys,hashlib,json,gzip,csv
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'reports'
sys.path.insert(0,str(ROOT/'src'))
import forecast as f
from hybrid import infer

def load(name):return json.loads((R/name).read_text())
class TestRetry(unittest.TestCase):
    def test_games_and_metrics(self):
        report=load('hybrid.json')
        first=load('v2.json')
        ids=sum((report[k] for k in ('trainingGames','validationGames','holdoutGames','freshGames','blindGames')),[])
        self.assertEqual(len(ids),76);self.assertEqual(len(set(ids)),76)
        self.assertEqual(report['blindGames'],[x['gameId'] for x in load('next.json')['selected']])
        self.assertEqual(len(report['blindGames']),6)
        splits=['historical','fresh','blind']
        with gzip.open(R/'hybrid-log.csv.gz','rt') as fp:
            rows=list(csv.DictReader(fp))
        self.assertEqual(len(rows),len({(row['game'],row['frame']) for row in rows}))
        targets=load('hybrid-alerts.json')
        for split in splits:
            s=[x for x in rows if x['split']==split]
            self.assertEqual(set(x['game'] for x in s),set(report[split]['games']))
            y=np.array([f.LABELS.index(x['outcome']) for x in s])
            for name in ('motion','position','neuralMotion','neuralPosition','old','baseline'):
                pred=np.zeros_like(y) if name=='baseline' else np.array([f.LABELS.index(x[name]) for x in s])
                result=f.report(y,pred)
                self.assertEqual(result['confusion'],report[split][name]['confusion'])
                self.assertAlmostEqual(result['accuracy'],report[split][name]['accuracy'])
                self.assertAlmostEqual(result['macroF1'],report[split][name]['macroF1'])
                if name in ('motion','position'):
                    queue=targets[name][split]
                    threshold=targets[name]['validation']['minScore']
                    self.assertEqual(threshold,queue['minScore'])
                    scores=np.array([float(x[name+'Score']) for x in s])
                    called=(pred!=0)&(scores>=threshold)
                    near=int((np.abs(scores-threshold)<=5.1e-8).sum())
                    self.assertLessEqual(abs(int(called.sum())-queue['calls']),near)
                    self.assertLessEqual(abs(int((called&(y==pred)).sum())-queue['correct']),near)
            if split!='blind':
                self.assertEqual(report[split]['neuralMotion']['confusion'],first[split]['motion']['confusion'])
                self.assertEqual(report[split]['neuralPosition']['confusion'],first[split]['position']['confusion'])
                self.assertEqual(report[split]['old']['confusion'],first[split]['old']['confusion'])

    def test_hybrid_export(self):
        m=load('hybrid.json')
        points=load('hybrid-checks.json')
        for k,width in [('motion',150),('position',93)]:
            filename='hybrid-'+k+'.json'
            self.assertEqual(hashlib.sha256((R/filename).read_bytes()).hexdigest(),m['sha256'][k])
            w=load(filename)
            self.assertEqual(w['trainingGames'],m['trainingGames'])
            self.assertEqual(w['validationGames'],m['validationGames'])
            inputs=np.array([x['x'][:width] for x in points])
            np.testing.assert_allclose(infer(w,inputs),[x['probabilities'][k] for x in points],atol=1.e-10,rtol=0)
