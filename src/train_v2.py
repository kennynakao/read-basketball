"""Train two READ models against a locked, game-disjoint development split."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import json, sys, hashlib, platform
import numpy as np
import torch, scipy
import candidate, forecast as f, dynamics

out=Path('v2')
def dataset(games,mode):
    xs=[];ys=[]
    for game in games:
        with np.load('features/'+game+'.npz') as z:
            xs.append(np.hstack((z['x'],z['extra'])) if mode=='motion' else z['x'])
            ys.append(z['y'])
    return np.vstack(xs),np.concatenate(ys).astype('int64')

def train(mode):
    out.mkdir(exist_ok=True)
    test=json.load(open('cloud.json'))
    val=test['validationGames']
    fit=[g for g in test['trainingGames'] if g not in val]
    assert len(set(fit+val+test['holdoutGames']))==64 and len(fit)==44 and len(val)==8
    x,y=dataset(fit,mode);vx,vy=dataset(val,mode)
    print(mode,'Training',x.shape,'validating',vx.shape,flush=True)
    assert len(y)==199377 and len(vy)==37930
    model=candidate.train(x,y,vx,vy)
    model.update(trainingGames=fit,validationGames=val,features=mode,version=2,
        dependencies=dict(python=platform.python_version(),numpy=np.__version__,torch=str(torch.__version__),scipy=scipy.__version__),
        trainingExamples=len(y),validationExamples=len(vy))
    if mode=='motion': model['historyFeatures']=list(dynamics.FEATURE_NAMES)
    path=out/('v2-'+mode+'.json')
    f.write(out,path.name,model)
    pred=f.encoded(json.loads(path.read_text()),vx).argmax(1)
    print('Valid',mode,f.report(vy,pred)['accuracy'],f.report(vy,pred)['macroF1'],f.report(vy,pred)['byClass']['pass'])
    print('Frozen',path,hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':
    for mode in (sys.argv[1:] or ['motion','position']):
        assert mode in ['motion','position']
        train(mode)
