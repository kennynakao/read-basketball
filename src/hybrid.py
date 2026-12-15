"""Portable NumPy inference for neural and tree ensembles. Trees use raw float32 inputs."""
import numpy as np

def infer(model,x):
    from forecast import encoded, probs
    x=np.asarray(x,dtype=np.float32)
    if not np.isfinite(x).all():raise ValueError('Expect finite features')
    base=encoded(model,x)
    if 'mix' not in model:return base
    mix=model['mix']
    a=mix['alpha']
    logits=(1-a)*np.log(np.maximum(base,1.e-100))+np.asarray(mix['offset'])
    idx=np.arange(len(x))
    for j,tree in enumerate(mix['trees']):
        t=np.asarray([n if len(n)==4 else [-1,n[0],0,0] for n in tree])
        col=t[:,0].astype(int);left=t[:,2].astype(int);right=t[:,3].astype(int)
        node=np.zeros(len(x),dtype=int)
        todo=idx
        for _ in range(len(tree)):
            here=node[todo];feature=col[here];done=feature<0
            if done.all(): break
            if done.any():
                todo=todo[~done];here=here[~done];feature=feature[~done]
            node[todo]=np.where(x[todo,feature]<=t[here,1],left[here],right[here])
        if (col[node]>=0).any(): raise ValueError('Cycle in prediction tree')
        logits[:,j%5]+=a*t[node,1]
    return probs(logits)
