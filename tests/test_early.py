"""Recompute every early-mode metric from the public forecast log."""
from pathlib import Path
import csv, gzip, hashlib, json, sys, unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'reports'
sys.path.insert(0,str(ROOT/'src'))
import forecast as f
from early import model_for
from hybrid import infer

def read(name):return json.loads((R/name).read_text())

class TestEarly(unittest.TestCase):
    def test_frozen_settings(self):
        settings=read('early-settings.json')
        weights=read('hybrid-motion.json')
        self.assertEqual(settings['weightsSHA256'],hashlib.sha256((R/'hybrid-motion.json').read_bytes()).hexdigest())
        model=model_for(settings,weights)
        cases=read('early-checks.json')
        x=np.array([row['x'] for row in cases])
        np.testing.assert_allclose(infer(model,x),[row['scores'] for row in cases],rtol=0,atol=1e-10)
    def test_predictions(self):
        r=read('early.json')
        h=read('hybrid.json')
        selected=[row['gameId'] for row in read('early-games.json')['selected']]
        self.assertEqual(len(selected),8)
        self.assertEqual(set(selected),set(r['final']['games']+r['final']['excluded']))
        self.assertEqual(r['final']['excluded'],['0021500599'])
        self.assertEqual(len(set(selected+sum((h[k] for k in ('trainingGames','validationGames','holdoutGames','freshGames','blindGames')),[]))),84)
        m=['old','neuralMotion','motion','early','neuralPosition','position','baseline']
        labels={k:i for i,k in enumerate(f.LABELS)}
        rows={key:[] for key in r}
        seen=set()
        with gzip.open(R/'early-log.csv.gz','rt') as handle:
            for line in csv.DictReader(handle):
                ident=line['game'],line['frame']
                self.assertNotIn(ident,seen);seen.add(ident)
                self.assertIn(line['game'],r[line['split']]['games'])
                rows[line['split']].append([labels[line['outcome']],float(line['lead'])>=.45]+[labels[line[n]] if n!='baseline' else 0 for n in m])
        for split,obs in rows.items():
            arr=np.array(obs,dtype=int)
            y=arr[:,0]; mask=(arr[:,1]>0)&(y>0)
            for j,n in enumerate(m):
                pred=arr[:,2+j]
                for subset,selected in [(r[split],np.ones(len(y),bool)),(r[split]['subsets']['earlyNamed'],mask),(r[split]['subsets']['named'],y>0)]:
                    rep=f.report(y[selected],pred[selected])
                    self.assertEqual(rep,subset[n])
                if n!='early' and split!='final':self.assertEqual(r[split][n],h[split][n])
