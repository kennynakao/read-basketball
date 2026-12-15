"""Reconstruct published samples, with additional history ending at the same cutoff."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import json, sys, hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import forecast as f
import dynamics

def build(game):
    target=Path('features')/(game+'.npz')
    if target.exists(): return game+' cached'
    raw=Path('data')/(game+'.json')
    if not raw.exists(): return game+' MISSING'
    for row in Path('games.txt').read_text().splitlines():
        parts=row.split()
        if len(parts)==3 and parts[1]==raw.name:
            archive=Path(parts[0])
            if archive.exists():
                data=archive.read_bytes()
                assert hashlib.sha1(('blob '+str(len(data))+'\0').encode()+data).hexdigest()==parts[2]
    g=f.load(raw)
    ev=f.events(g)
    x,r,_=f.sample_game(g,ev)
    extra=dynamics.augment(g,r)
    i,owner,y,evt=r.T
    lead=np.asarray([float(ev[k]['time']-g.time[j]) if k>=0 else -1 for j,k in zip(i,evt)])
    stable=(g.owner[i]==owner)&(g.owner[i-3]==owner)&(g.owner[i-5]==owner)
    assert np.isfinite(x).all() and np.isfinite(extra).all()
    tmp=target.with_suffix('.tmp.npz')
    np.savez(tmp,x=x,y=y.astype(np.int8),extra=extra,period=g.quarter[i],clock=g.clock[i],lead=lead,stable=stable,rows=r)
    tmp.replace(target)
    return game+' ready '+str(len(x))
if __name__=='__main__':
    old=json.load(open('cloud.json'))
    games=sys.argv[1:] or old['trainingGames']+old['holdoutGames']
    Path('features').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=int(os.getenv('WORKERS','2'))) as pool:
        tasks=[pool.submit(build,game) for game in games]
        for job,game in zip(tasks,games):
            try: print(job.result(),flush=True)
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(game,'ERROR',repr(e),flush=True)
