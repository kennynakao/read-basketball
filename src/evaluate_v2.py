"""Evaluate frozen models on original games and a later, independent test slate."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
import csv, gzip, json, hashlib
from pathlib import Path
import forecast as f
from forecast_tracking import LABELS
OUT=Path('v2')
def read(p):
    return json.loads(Path(p).read_text())
def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def compare(games,weights,log,group,examples):
    all_y=[]; pred={name:[] for name in weights}; leads=[]; stable=[]; margins=[]
    by_game={}
    for gid in games:
        with np.load('features/'+gid+'.npz') as z:
            y=z['y'].astype(int); x=z['x']; motion=np.column_stack([x,z['extra']])
            lead=z['lead']; st=z['stable'];period=z['period']; clock=z['clock']; rows=z['rows']
        scores={k:f.encoded(w, motion if k=='motion' else x) for k,w in weights.items()}
        calls={k:s.argmax(1) for k,s in scores.items()}
        by_game[gid]={k:f.report(y,c) for k,c in calls.items()}
        by_game[gid]['baseline']=f.report(y,np.zeros_like(y))
        for k in weights:pred[k].append(calls[k])
        all_y.append(y); leads.append(lead);stable.append(st)
        margins.append([len(y)]+[int((calls[k]==y).sum()) for k in ('motion','position','old')]+[int((y==0).sum())])
        for i in range(len(y)):
            log.writerow([group,gid,int(rows[i,0]),period[i],f'{clock[i]:.2f}',LABELS[y[i]],f'{lead[i]:.3f}',int(st[i])]+[LABELS[calls[k][i]] for k in weights]+[f'{scores[k][i].max():.7f}' for k in weights])
        for i in range(0,len(y),900):
            examples.append(dict(game=gid,frame=int(rows[i,0]),x=motion[i].tolist(),probabilities={k:s[i].tolist() for k,s in scores.items()}))
    y=np.concatenate(all_y); lead=np.concatenate(leads); st=np.concatenate(stable)
    calls={k:np.concatenate(v) for k,v in pred.items()}
    calls['baseline']=np.zeros_like(y)
    result={k:f.report(y,c) for k,c in calls.items()}
    result['games']=games;result['byGame']=by_game
    results={}
    for key,mask in [('stableControl',st),('earlyNamed',(lead>=.45-1.e-8)&(y>0)),('lateNamed',(lead>0)&(lead<.45-1.e-8)),('named',y>0)]:
        results[key]={k:f.report(y[mask],c[mask]) for k,c in calls.items()}
    result['subsets']=results
    # Resample paired games, preserving each game's entire possession sequence.
    a=np.array(margins);idx=np.random.default_rng(497).integers(0,len(a),size=(10000,len(a)))
    summed=a[idx].sum(1); acc=summed[:,1:]/summed[:,0,None]
    result['bootstrap']={}
    for j,k in enumerate(('motion','position')):
        info={'accuracy95':np.quantile(acc[:,j],[.025,.975]).tolist()}
        for column,ref in ((2,'old'),(3,'baseline')):
            info[ref+'Gain95']=np.quantile(acc[:,j]-acc[:,column],[.025,.975]).tolist()
            info[ref+'GamesWon']=int((a[:,j+1]>a[:,column+1]).sum())
        result['bootstrap'][k]=info
    for k in calls:
        print(group,k,len(y),round(result[k]['accuracy'],5),round(result[k]['macroF1'],5),'pass F1',round(result[k]['byClass']['pass']['f1'],5))
    return result

def main():
    old=read('cloud.json')
    paths={'old':Path('cloud-weights.json'),'position':OUT/'v2-position.json','motion':OUT/'v2-motion.json'}
    weights={k:read(v) for k,v in paths.items()}
    assert digest(paths['old'])==old['sha256']
    selection=read('fresh-manifest.json')
    fresh=[x['gameId'] for x in selection['selected']]
    hist=old['holdoutGames'];fit=weights['motion']['trainingGames'];val=weights['motion']['validationGames']
    assert set(val+fit)==set(old['trainingGames']) and len(fresh)==6
    assert len(set(fit+val+hist+fresh))==70
    assert weights['position']['trainingGames']==fit and weights['position']['validationGames']==val
    result=dict(trainingGames=fit,validationGames=val,holdoutGames=hist,freshGames=fresh,
        sha256={k:digest(p) for k,p in paths.items()},labels=list(LABELS),horizonSeconds=1.5,
        trainingExamples=weights['motion']['trainingExamples'],validationExamples=weights['motion']['validationExamples'])
    examples=[]
    with gzip.open(OUT/'v2-log.csv.gz','wt',newline='') as fh:
        log=csv.writer(fh)
        log.writerow(['split','game','frame','quarter','clock','outcome','lead','stable','old','position','motion','oldScore','positionScore','motionScore'])
        result['historical']=compare(hist,weights,log,'historical',examples)
        assert result['historical']['old']['confusion']==old['pooled']['confusion']
        result['fresh']=compare(fresh,weights,log,'fresh',examples)
    f.write(OUT,'v2.json',result)
    f.write(OUT,'v2-checks.json',examples)
    f.write(OUT,'fresh-manifest.json',selection)

if __name__=='__main__': main()
