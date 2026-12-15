"""Choose an early-read operating point using validation only. Then verify on later games."""
import os
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[key]='1'
from pathlib import Path
import sys, json, csv, gzip, hashlib
import numpy as np
import forecast as f
from hybrid import infer

out=Path('early')
def read(name):return json.loads(Path(name).read_text())
def rows(games):
    batches=[]
    for game in games:
        with np.load('features/'+game+'.npz') as z:
            if len(z["y"])==0:continue
            batches.append((np.column_stack((z['x'],z['extra'])),z['y'].astype(int),z['lead'],z['rows'][:,0],np.repeat(game,len(z['y']))))
    return tuple(np.concatenate(col) for col in zip(*batches))

def choose(y,lead,base,mixed):
    """Search only the validation games. Penalize losses relative to the neural model."""
    early=(lead>=.45-1e-8)&(y>0)
    support=np.bincount(y,minlength=5)
    def metrics(pred):
        c=np.bincount(y*5+pred,minlength=25).reshape(5,5)
        hit=np.diag(c)
        precision=hit[1:].sum()/max(1,c[:,1:].sum())
        f1=2.*hit/(support+c.sum(0))
        return np.r_[hit.sum()/len(y),f1.mean(),(y[early]==pred[early]).mean(),precision,hit/support]
    target=metrics(base.argmax(1))
    # Seek an extra 1.2 points of early recall, keeping each named class close to neural recall.
    def score(raw,b):
        m=metrics((raw+b).argmax(1))
        short=np.maximum(0,target[5:]*.94-m[5:]).sum()
        penalty=4*max(0,target[2]+.012-m[2])+2*max(0,target[0]-.002-m[0])+2*max(0,target[1]-m[1])+1.3*short
        return float(m[0]+.45*m[1]+.12*m[3]-penalty-.001*(b@b))
    best=(-1e9,None,None)
    first=np.log(np.maximum(base,1e-90));second=np.log(np.maximum(mixed,1e-90))
    for a in [0.,.25,.5,.75,1.,1.25,1.5]:
        raw=first+(second-first)*a
        bias=np.zeros(5);value=score(raw,bias)
        for d in np.arange(-.12,.401,.02):
            b=np.array([0,d,d,d,d])
            s=score(raw,b)
            if s>value:value,bias=s,b
        for step in [.15,.10,.07,.04,.025,.015,.009]:
            for j in (2,4,3,1):
                center=bias.copy()
                for sign in (-1,1):
                    b=center.copy();b[j]+=sign*step
                    s=score(raw,b)
                    if s>value:value,bias=s,b
        if value>best[0]:best=value,a,bias
    return best[1:]
def model_for(settings,hybrid):
    return {**hybrid,'mix':{**hybrid['mix'],'offset':settings['offset'],'alpha':settings['alpha']}}
def fit():
    out.mkdir(exist_ok=True)
    x,y,lead,_,_=rows(hybrid['validationGames'])
    net=f.encoded(hybrid,x);mixed=infer(hybrid,x)
    a,bias=choose(y,lead,net,mixed)
    mix=hybrid['mix']
    settings={'offset':(np.array(mix['offset'])*a+bias).tolist(),'alpha':mix['alpha']*a,
              'weightsSHA256':hashlib.sha256(Path('retry/hybrid-motion.json').read_bytes()).hexdigest()}
    p=infer(model_for(settings,hybrid),x)
    np.testing.assert_allclose(p,f.probs((1-a)*np.log(net)+a*np.log(mixed)+bias),atol=1e-9,rtol=0)
    early=(lead>=.45-1e-8)&(y>0)
    for k,mat in [('neural',net),('motion',mixed),('early',p)]:
        pred=mat.argmax(1)
        settings[k]={'validation':f.report(y,pred),'earlyAccuracy':float((pred[early]==y[early]).mean())}
        print('Validation',k,round((pred==y).mean(),5),round(settings[k]['earlyAccuracy'],5),flush=True)
    f.write(out,'early-settings.json',settings)
    print('Frozen',settings['alpha'],settings['offset'],hashlib.sha256((out/'early-settings.json').read_bytes()).hexdigest(),flush=True)

def evaluate():
    cfg=read(out/'early-settings.json')
    assert cfg['weightsSHA256']==hashlib.sha256(Path('retry/hybrid-motion.json').read_bytes()).hexdigest()
    earlyModel=model_for(cfg,hybrid)
    r=read('retry/hybrid.json')
    games=[g['gameId'] for g in read('early-games.json')['selected']]
    splits={'final':games,**{k:r[k]['games'] for k in ['historical','fresh','blind']}}
    assert len(games)==8 and len(set(sum(splits.values(),[])+r['trainingGames']+r['validationGames']))==84
    models={'old':read('cloud-weights.json'),'neuralMotion':read('v2/v2-motion.json'),'motion':hybrid,'early':earlyModel,
            'neuralPosition':read('v2/v2-position.json'),'position':read('retry/hybrid-position.json')}
    report={};checks=[]
    with gzip.open(out/'early-log.csv.gz','wt',newline='') as handle:
        writer=csv.writer(handle)
        writer.writerow(['split','game','frame','lead','outcome']+list(models)+['earlyScore'])
        for k,ids in splits.items():
            x,y,lead,frames,game=rows(ids)
            excluded=[g for g in ids if not (game==g).any()]
            ids=[g for g in ids if g not in excluded]
            p={m:infer(w,x[:,:len(w['mean'])]) for m,w in models.items()}
            predictions={m:s.argmax(1) for m,s in p.items()}
            predictions['baseline']=np.zeros_like(y)
            early=(lead>=.45-1e-8)&(y>0)
            def metrics(mask):
                return {m:f.report(y[mask],v[mask]) for m,v in predictions.items()}
            data=metrics(np.ones(len(y),dtype=bool))
            data.update(games=ids,excluded=excluded,subsets={'earlyNamed':metrics(early),'named':metrics(y>0)},byGame={})
            for gid in ids:
                selected=(game==gid)
                data['byGame'][gid]=dict(metrics(selected),earlyNamed=metrics(selected&early))
                for i in np.flatnonzero(selected)[::1400]:
                    checks.append(dict(game=gid,frame=int(frames[i]),x=x[i].tolist(),scores=p['early'][i].tolist()))
            for m in predictions:
                if k!='final' and m!='early':assert data[m]['confusion']==r[k][m]['confusion']
                print(k,m,round(data[m]['accuracy'],5),round(data[m]['macroF1'],5),round(data['subsets']['earlyNamed'][m]['accuracy'],5),flush=True)
            for i in range(len(y)):
                writer.writerow([k,game[i],frames[i],round(lead[i],4),f.LABELS[y[i]]]+[f.LABELS[predictions[m][i]] for m in models]+[round(p['early'][i].max(),8)])
            report[k]=data
    for name,value in [('early.json',report),('early-checks.json',checks),('early-games.json',read('early-games.json'))]:f.write(out,name,value)
    print('COMPLETE',flush=True)
if __name__=='__main__':
    hybrid=read('retry/hybrid-motion.json')
    if sys.argv[1:]==['--fit']:fit()
    elif sys.argv[1:]==['--evaluate']:evaluate()
    else:raise SystemExit('Pass --fit or --evaluate')
