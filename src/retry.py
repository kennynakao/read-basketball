"""Train a second, validation-selected hybrid and score it on one more blind slate."""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[k]='1'
import json, gzip, csv, hashlib, sys
from pathlib import Path
import numpy as np
import forecast as f
import lightgbm as lgb
from hybrid import infer
OUT=Path('retry')
def read(p): return json.loads(Path(p).read_text())
def data(games,mode):
    x=[];y=[]
    for game in games:
        with np.load('features/'+game+'.npz') as z:
            x.append(z['x'] if mode=='position' else np.column_stack([z['x'],z['extra']]))
            y.append(z['y'])
    return np.vstack(x),np.concatenate(y).astype(int)
def flatten(tree):
    nodes=[]
    def walk(node):
        j=len(nodes)
        nodes.append(None)
        if 'leaf_value' in node: nodes[j]=[node['leaf_value']]
        else:
            assert node['decision_type']=='<='
            nodes[j]=[node['split_feature'],node['threshold'],walk(node['left_child']),walk(node['right_child'])]
        return j
    walk(tree)
    return nodes
def choose(y,base,raw):
    # Choose a more accurate decision rule while retaining recognition of named actions.
    base_result=f.report(y,np.argmax(base,1))
    y5=y*5;support=np.bincount(y,minlength=5)
    best=None
    for alpha in (.0,.25,.45,.65,.85,1.):
        logits=(1-alpha)*np.log(base)+alpha*raw
        bias=np.zeros(5)
        def score(b):
            conf=np.bincount(y5+np.argmax(logits+b,axis=1),minlength=25).reshape(5,5)
            hit=np.diag(conf)
            recall=hit/support
            acc=float(hit.sum()/len(y))
            f1=2.*hit/(support+conf.sum(0))
            macro=float(f1.mean())
            reduction=max(0.,base_result['macroF1']-.003-macro)
            passloss=max(0.,base_result['byClass']['pass']['f1']-.018-f1[1])
            recall_loss=sum(max(0.,base_result['byClass'][name]['recall']*.70-recall[i]) for i,name in enumerate(f.LABELS[1:],1))
            rank=acc+.45*macro-3*reduction-1.8*passloss-1.4*recall_loss-.0004*(b@b)
            return float(rank),acc,macro
        stats=score(bias)
        for a in np.arange(-.35,1.101,.1):
            b=np.array([0,a,a*1.65,a*1.35,a])
            val=score(b)
            if val>stats:stats,bias=val,b
        for amount in (.32,.20,.12,.07,.045,.025):
            for i in (2,3,4,1):
                initial=bias.copy()
                for sign in [-1,1]:
                    b=initial.copy();b[i]+=amount*sign
                    val=score(b)
                    if val>stats:stats,bias=val,b
        if best is None or stats>best[0]:best=stats,alpha,bias
        print('mix option',alpha,*[round(a,5) for a in stats],flush=True)
    return best
def fit(mode):
    OUT.mkdir(exist_ok=True)
    model=read('v2/v2-'+mode+'.json')
    fitgames,valid=model['trainingGames'],model['validationGames']
    x,y=data(fitgames,mode); vx,vy=data(valid,mode)
    print('Train',mode,x.shape,vx.shape,lgb.__version__,flush=True)
    params=dict(objective='multiclass',num_class=5,metric='multi_logloss',learning_rate=.069,
       num_leaves=31, min_data_in_leaf=115,lambda_l2=3.5,feature_fraction=.73,
       bagging_fraction=.85,bagging_freq=1,seed=311,max_bin=95,num_threads=2,
       force_col_wise=True,deterministic=True,verbosity=-1)
    ds=lgb.Dataset(x,label=y); val=lgb.Dataset(vx,label=vy,reference=ds)
    gb=lgb.train(params,ds,num_boost_round=240,valid_sets=[val],
          callbacks=[lgb.early_stopping(22,verbose=False),lgb.log_evaluation(40)])
    base=f.encoded(model,vx); raw=gb.predict(vx,raw_score=True,num_threads=2)
    stats,alpha,bias=choose(vy,base,raw)
    trees=[flatten(t['tree_structure']) for t in gb.dump_model()['tree_info']] if alpha else []
    model['mix']=dict(alpha=alpha,offset=bias.tolist(),trees=trees)
    model['priorValidation']=model.pop('validation')
    model['version']='2.1'; model['model']='validation-blend'
    model['dependencies']['lightgbm']=lgb.__version__
    model['boostingRounds']=gb.best_iteration
    p=infer(model,vx)
    expected=f.probs((1-alpha)*np.log(base)+alpha*raw+bias)
    np.testing.assert_allclose(p,expected,atol=1.e-10,rtol=0)
    model['validation']=f.report(vy,p.argmax(1))
    name='hybrid-'+mode+'.json'
    f.write(OUT,name,model)
    print('Frozen',name,hashlib.sha256((OUT/name).read_bytes()).hexdigest(),alpha,stats,bias,flush=True)
if __name__=='__main__':
    for mode in sys.argv[1:] or ['motion','position']:
        assert mode in ['motion','position']
        fit(mode)
