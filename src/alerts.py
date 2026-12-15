"""Optional review queue. Fix named-call cutoffs on validation, then report precision and coverage together."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import json
from pathlib import Path
import numpy as np
import forecast as f
OUT=Path('v2')

def ids(rows):
    return {k:rows.count(k) for k in f.LABELS[1:]}
def summarize(y, predictions, scores, threshold):
    named=predictions>0
    selected=named & (scores>=threshold)
    hit=selected & (predictions==y)
    return dict(minScore=float(threshold),n=len(y),calls=int(selected.sum()),correct=int(hit.sum()),
        precision=float(hit.sum()/max(1,selected.sum())),fractionOfWindows=float(selected.mean()),
        namedRecall=float(hit.sum()/max(1,(y>0).sum())),mix=ids([f.LABELS[v] for v in predictions[selected]]))
def run(mode):
    def joined(files):
        pred=[];score=[];truth=[]
        for game in files:
            with np.load('features/'+game+'.npz') as z:
                x=z['x'] if mode=='position' else np.column_stack([z['x'],z['extra']])
                prob=f.encoded(w,x)
                pred.append(prob.argmax(1));score.append(prob.max(1));truth.append(z['y'])
        return tuple(np.concatenate(z) for z in [truth,pred,score])
    w=json.loads((OUT/('v2-'+mode+'.json')).read_text())
    y,p,s=joined(w['validationGames'])
    t=float(np.quantile(s[p>0],.9))
    result={'validation':summarize(y,p,s,t)}
    print('Fixed',mode,round(t,6),flush=True)
    original=json.loads(Path('cloud.json').read_text())
    fresh=json.loads(Path('fresh-manifest.json').read_text())
    for split,slate in [('historical',original['holdoutGames']),('fresh',[z['gameId'] for z in fresh['selected']])]:
        y,p,s=joined(slate)
        result[split]=summarize(y,p,s,t)
    return result
if __name__=='__main__':
    data={mode:run(mode) for mode in ('motion','position')}
    f.write(OUT,'v2-alerts.json',data)
