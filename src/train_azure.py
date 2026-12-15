"""Reproducible low-memory trainer for READ. Run without secrets on a cloud CPU."""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
import sys, json, hashlib
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import forecast as f

def prepare(path):
    source,target=map(Path,path)
    key=target/source.stem
    packed=key.with_suffix('.npz')
    if not packed.exists():
        g=f.load(source)
        e=f.events(g)
        x,r,stats=f.sample_game(g,e)
        if len(r)==0: raise ValueError(f"No scorable samples for {source.stem}")
        np.savez(packed,x=x,y=r[:,2],period=g.quarter[r[:,0]],clock=g.clock[r[:,0]],rows=r,meta=json.dumps(stats))
    print("Prepared",source.stem,flush=True)
    return str(packed)

def run(args):
    d=args.out
    d.mkdir(exist_ok=True,parents=True)
    games=sorted((p for p in args.tracking.glob('*.json') if p.stem.isdecimal()),key=f.raw_key)
    if len(games)<5: raise ValueError('Minimum five games')
    if args.test_start:
        n=sum(f.raw_key(p)[0]<args.test_start for p in games)
    else:
        n=int(len(games)*.8)
    if n<4 or n>=len(games): raise ValueError("Need four development games and at least one test game")
    val_start=n-max(1,n//6)
    print("Fit through",f.raw_key(games[val_start-1]),"validation through",f.raw_key(games[n-1]),"testing from",f.raw_key(games[n]),flush=True)
    cache=d/'compact'; cache.mkdir(exist_ok=True)
    def repeat(files):
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for _ in pool.map(prepare,[(str(p),str(cache)) for p in files]):pass
    repeat(games[:n])
    def arrays(p):
        with np.load(cache/(p.stem+'.npz')) as z:return z["x"],z["y"].astype(int)
    def block(batch):
        xy=[arrays(p) for p in batch]
        return np.vstack([x for x,y in xy]),np.concatenate([y for x,y in xy])
    x,y=block(games[:val_start]);vx,vy=block(games[val_start:n])
    print("Fit",len(y),"validate",len(vy),flush=True)
    candidates={'natural':lambda a,b:f.linear_model(a,b,0,.008),
                'weighted':lambda a,b:f.linear_model(a,b,.55,.01),
                'mlp':lambda a,b:f.mlp_model(a,b,'cpu')}
    validation={}
    for name,fit in candidates.items():
        weights=fit(x,y)
        validation[name]=f.report(vy,f.encoded(weights,vx).argmax(1))
        print(name,validation[name]['accuracy'],validation[name]['macroF1'],flush=True)
    name=max(validation,key=lambda k:validation[k]['macroF1'])
    x=np.vstack([x,vx]);y=np.concatenate([y,vy])
    model=candidates[name](x,y)
    model.update(model=name,labels=f.LABELS,horizonSeconds=f.HORIZON,seed=f.SEED,trainingGames=[p.stem for p in games[:n]])
    f.write(d,"fitted.json",model)
    digest=hashlib.sha256((d/'fitted.json').read_bytes()).hexdigest()
    print('Frozen',name,digest,flush=True)
    most=np.bincount(y).argmax()
    train_count=len(y)
    del x,y,vx,vy
    repeat(games[n:])
    reports={}; all_y=[]; calls=[]; scores=[]
    with (d/'log.csv').open('w') as fh:
        fh.write('game,quarter,clock,forecast,outcome,score\n')
        for p in games[n:]:
            x,y=arrays(p)
            with np.load(cache/(p.stem+'.npz')) as z: period=z['period'];clock=z['clock']
            pred=f.encoded(model,x)
            guess=pred.argmax(1)
            reports[p.stem]=f.report(y,guess)
            calls.append(guess);all_y.append(y);scores.append(pred.max(1))
            for i,which in enumerate(guess):
                fh.write(f'{p.stem},{period[i]},{clock[i]:.2f},{f.LABELS[which]},{f.LABELS[y[i]]},{pred[i,which]:.6f}\n')
    y=np.concatenate(all_y);guess=np.concatenate(calls)
    result=dict(trainingGames=model['trainingGames'],validationGames=[p.stem for p in games[val_start:n]],
        holdoutGames=[p.stem for p in games[n:]],examples=train_count,validation=validation,
        choice=name,sha256=digest,taxonomy=f.LABELS,pooled=f.report(y,guess,np.concatenate(scores)),
        baseline=f.report(y,np.full(len(y),most)),byGame=reports,order=[f.raw_key(p) for p in games])
    f.write(d,"metrics.json",result)
    print('Score',len(y),result['pooled']['accuracy'],result['pooled']['macroF1'],'baseline',result['baseline']['accuracy'],flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--tracking',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--test-start',help="First holdout game date, YYYY-MM-DD")
    run(parser.parse_args())
