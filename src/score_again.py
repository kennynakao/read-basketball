"""Compare fixed hybrid candidates, neural nets, and the original on all three chronological slates."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import forecast as f
from hybrid import infer
from pathlib import Path
import json,csv,gzip,hashlib
from alerts import summarize

def read(p):return json.loads(Path(p).read_text())
def wd(p):return hashlib.sha256(p.read_bytes()).hexdigest()
root=Path('retry')
def run():
    first=read('v2/v2.json')
    sets={'historical':first['holdoutGames'],'fresh':first['freshGames'],'blind':[i['gameId'] for i in read('next.json')['selected']]}
    assert len(set(sum(sets.values(),[])+first['trainingGames']+first['validationGames']))==76
    paths={'old':Path('cloud-weights.json'),'neuralPosition':Path('v2/v2-position.json'),'neuralMotion':Path('v2/v2-motion.json'),
           'position':root/'hybrid-position.json','motion':root/'hybrid-motion.json'}
    models={k:read(v) for k,v in paths.items()}
    result={k:first[k] for k in ('trainingGames','validationGames','holdoutGames','freshGames','horizonSeconds','trainingExamples','validationExamples','labels')}
    result.update(blindGames=sets['blind'],sha256={k:wd(p) for k,p in paths.items()})
    alerts={'motion':{},'position':{}}
    examples=[]
    with gzip.open(root/'hybrid-log.csv.gz','wt',newline='') as out:
        log=csv.writer(out)
        log.writerow(['split','game','frame','quarter','clock','outcome','lead','stable']+list(models)+[k+'Score' for k in models])
        for split,games in [('validation',first['validationGames']),*sets.items()]:
            table=[]
            for gid in games:
                with np.load('features/'+gid+'.npz') as z:
                    table.append(dict(x=np.column_stack([z['x'],z['extra']]),gid=np.repeat(gid,len(z['x'])),frame=z['rows'][:,0],**{k:z[k] for k in ['y','period','clock','lead','stable']}))
            d={k:np.concatenate([r[k] for r in table]) for k in table[0]}
            x=d.pop('x');y=d['y'].astype(int);lead=d['lead'];del table
            scores={};pred={};r={};print('Scoring',split,len(y),flush=True)
            for k,m in models.items():
                if split=='validation' and k not in ['motion','position']:continue
                scores[k]=infer(m,x[:,:len(m['mean'])])
                pred[k]=scores[k].argmax(1)
                r[k]=f.report(y,pred[k])
                if k in alerts:
                    s=scores[k].max(1)
                    if split=='validation':t=float(np.quantile(s[pred[k]>0],.90))
                    else: t=alerts[k]['validation']['minScore']
                    alerts[k][split]=summarize(y,pred[k],s,t)
                print(k,round(r[k]['accuracy'],6),round(r[k]['macroF1'],5),flush=True)
            if split=='validation': continue
            pred['baseline']=np.zeros_like(y)
            r['baseline']=f.report(y,pred['baseline'])
            r['games']=games
            r['byGame']={}
            totals=[]
            for gid in games:
                mask=d['gid']==gid
                r['byGame'][gid]={k:f.report(y[mask],z[mask]) for k,z in pred.items()}
                totals.append([int(mask.sum())]+[int((z[mask]==y[mask]).sum()) for z in pred.values()])
                for i in np.flatnonzero(mask)[::900]:
                    examples.append(dict(game=gid,frame=int(d['frame'][i]),x=x[i].tolist(),probabilities={k:s[i].tolist() for k,s in scores.items()}))
            r['subsets']={name:{k:f.report(y[mask],z[mask]) for k,z in pred.items()} for name,mask in [('stableControl',d['stable']),('earlyNamed',(lead>=.45-1.e-8)&(y>0)),('lateNamed',(lead>0)&(lead<.45-1.e-8)),('named',y>0)]}
            totals=np.array(totals); idx=np.random.default_rng(497).integers(0,len(games),size=(10000,len(games)))
            sums=totals[idx].sum(1); acc=sums[:,1:]/sums[:,0,None]
            r['bootstrap']={}
            for key in ('motion','position'):
                col=list(pred).index(key)
                info={'accuracy95':np.quantile(acc[:,col],[.025,.975]).tolist()}
                for ref in ('baseline','old','neuralMotion','neuralPosition'):
                    refcol=list(pred).index(ref)
                    info[ref+'Gain95']=np.quantile(acc[:,col]-acc[:,refcol],[.025,.975]).tolist()
                    info[ref+'GamesWon']=int((totals[:,col+1]>totals[:,refcol+1]).sum())
                r['bootstrap'][key]=info
            for i in range(len(y)):
                log.writerow([split,d['gid'][i],d['frame'][i],d['period'][i],f"{d['clock'][i]:.2f}",f.LABELS[y[i]],f'{lead[i]:.3f}',int(d['stable'][i])]+[f.LABELS[pred[k][i]] for k in models]+[f'{scores[k][i].max():.7f}' for k in models])
            if split!='blind':
                for k,j in [('neuralPosition','position'),('neuralMotion','motion'),('old','old')]:
                    assert r[k]['confusion']==first[split][j]['confusion']
            result[split]=r
    for key,data in [('hybrid',result),('hybrid-checks',examples),('hybrid-alerts',alerts),('next',read('next.json'))]:
        f.write(root,key+'.json',data)
    print('COMPLETE',flush=True)
if __name__=='__main__':run()
