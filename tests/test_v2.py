"""Reproduce the model comparisons and ensure no test games entered validation."""
from pathlib import Path
import sys, csv, gzip, unittest, json, hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import forecast as f

REPORTS=ROOT/'reports'
def read(name): return json.loads((REPORTS/name).read_text())

class VerifiedForecast(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metrics=read('v2.json')
        cls.weights={'old':read('cloud-weights.json'),'motion':read('v2-motion.json'),'position':read('v2-position.json')}
    def test_disjoint_games(self):
        r=self.metrics
        sets=[r[k] for k in ['trainingGames','validationGames','holdoutGames','freshGames']]
        self.assertEqual([len(s) for s in sets],[44,8,12,6])
        self.assertEqual(len(set(sum(sets,[]))),70)
        self.assertEqual(sets[-1],[x['gameId'] for x in read('fresh-manifest.json')['selected']])
        old=read('cloud.json')
        self.assertEqual(sets[0]+sets[1],old['trainingGames'])
        self.assertEqual(sets[2],old['holdoutGames'])
        for key in ('motion','position'):
            self.assertEqual(self.weights[key]['trainingGames'],sets[0])
            self.assertEqual(self.weights[key]['validationGames'],sets[1])
    def test_frozen_weights_and_scores(self):
        samples=read('v2-checks.json')
        self.assertEqual({s['game'] for s in samples},set(self.metrics['holdoutGames']+self.metrics['freshGames']))
        for k,w in self.weights.items():
            name='cloud-weights.json' if k=='old' else 'v2-'+k+'.json'
            self.assertEqual(hashlib.sha256((REPORTS/name).read_bytes()).hexdigest(),self.metrics['sha256'][k])
            width=150 if k=='motion' else 93
            self.assertEqual(len(w['mean']),width)
            p=f.encoded(w,np.array([s['x'][:width] for s in samples]))
            np.testing.assert_allclose(p,[s['probabilities'][k] for s in samples],rtol=0,atol=1e-10)
    def test_benchmark_from_log(self):
        labels=list(f.LABELS)
        conf={(split,model):np.zeros((5,5),int) for split in ('historical','fresh') for model in ('motion','old','position','baseline')}
        seen=set()
        with gzip.open(REPORTS/'cloud-log.csv.gz','rt') as old, gzip.open(REPORTS/'v2-log.csv.gz','rt') as new:
            v1=csv.DictReader(old)
            for row in csv.DictReader(new):
                split=row['split']; game=row['game']
                self.assertIn(game,self.metrics[split]['games'])
                self.assertNotIn((game,row['frame']),seen)
                seen.add((game,row['frame']))
                if split=='historical':
                    a=next(v1)
                    for k in ('game','quarter','clock','outcome'): self.assertEqual(a[k],row[k])
                    self.assertEqual(a['forecast'],row['old'])
                    self.assertLess(abs(float(a['score'])-float(row['oldScore'])),1e-6)
                actual=labels.index(row['outcome'])
                for name in ('motion','old','position','baseline'):
                    pred=0 if name=='baseline' else labels.index(row[name])
                    conf[split,name][actual,pred]+=1
            self.assertIsNone(next(v1,None))
        for (split,name),matrix in conf.items():
            target=self.metrics[split][name]
            self.assertEqual(matrix.tolist(),target['confusion'])
            self.assertEqual(int(matrix.sum()),target['samples'])
            self.assertAlmostEqual(matrix.trace()/matrix.sum(),target['accuracy'])
            self.assertAlmostEqual(np.mean(2*matrix.diagonal()/(matrix.sum(1)+matrix.sum(0))),target['macroF1'])
    def test_review_queue_cutoff_and_precision(self):
        scores=read('v2-alerts.json')
        with gzip.open(REPORTS/'v2-log.csv.gz','rt') as file:
            rows=list(csv.DictReader(file))
        for mode,branches in scores.items():
            for split in ('historical','fresh'):
                result=branches[split]
                self.assertEqual(result['minScore'],branches['validation']['minScore'])
                subset=[x for x in rows if x['split']==split and x[mode]!='other']
                passing=[x for x in subset if float(x[mode+'Score'])>=result['minScore']]
                # Winning scores in the CSV are rounded to seven decimal places.
                near=sum(abs(float(x[mode+'Score'])-result['minScore'])<5.1e-8 for x in subset)
                self.assertLessEqual(abs(len(passing)-result['calls']),near)
                self.assertLessEqual(abs(sum(x[mode]==x['outcome'] for x in passing)-result['correct']),near)
                self.assertAlmostEqual(result['calls']/result['n'],result['fractionOfWindows'])
                self.assertAlmostEqual(result['correct']/max(1,result['calls']),result['precision'])

    def test_reviewed_film_uses_two_snapshots(self):
        records=read('v2-film.json')
        self.assertEqual(len(records),7)
        for file,record in records.items():
            doc=json.loads((ROOT/'examples/film'/file).read_text())
            for mode in ('old','position'):
                w=self.weights[mode] if mode=='old' else read('hybrid-position.json')
                out=f.inference(doc,w)
                self.assertEqual(out['prediction'],record[mode]['prediction'])
                np.testing.assert_allclose(list(out['probabilities'].values()),list(record[mode]['probabilities'].values()),atol=1.e-9)
                self.assertLessEqual(out['inputEndTime'],doc.get('cutoffTime',0))

    def test_features_cover_gallery(self):
        gallery=json.loads((ROOT/'examples/model/replays.json').read_text())['clips']
        feats=read('v2-features.json')
        self.assertEqual(set(feats),{g['id'] for g in gallery})
        matrix=np.array(list(feats.values()))
        self.assertTrue(np.isfinite(matrix).all())
        self.assertEqual(matrix.shape,(30,150))
        for g in gallery:
            for k in ('trainingGames','validationGames','holdoutGames','freshGames'):
                self.assertNotIn(g['gameId'],self.metrics[k])
