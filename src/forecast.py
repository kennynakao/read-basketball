"""Train or apply a causal SportVU next-action forecast."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import numpy as np
from scipy.optimize import minimize
from forecast_tracking import LABELS, HORIZON, events, load

SEED = 41
STEP = .40
RIM = np.array([5.25,25.0])


def scale_features(now, past, side, owner, dt):
    """Use only player positions at the cutoff and roughly half a second before it."""
    now=np.asarray(now,dtype=float).copy()
    past=np.asarray(past,dtype=float).copy()
    side=np.asarray(side)
    offense=np.flatnonzero(side==side[owner]); defense=np.flatnonzero(side!=side[owner])
    if len(offense)!=5 or len(defense)!=5:
        raise ValueError("A forecast needs two five-player lineups.")
    if np.median(now[offense,0])>47:
        now[:,0]=94-now[:,0]; past[:,0]=94-past[:,0]
    if now[owner,1]>25:
        now[:,1]=50-now[:,1]; past[:,1]=50-past[:,1]
    v=(now-past)/dt
    p=now[owner]; h=v[owner]
    nr=np.linalg.norm(now-RIM,axis=1)
    advance=(np.linalg.norm(past-RIM,axis=1)-nr)/dt
    own_dist=np.linalg.norm(now-p,axis=1)
    pair=np.linalg.norm(now[:,None]-now[None,:],axis=2)
    gap=pair[:,defense].min(axis=1)
    nearest=np.argsort(own_dist[defense],kind="stable")
    others=np.array([x for x in offense if x!=owner],dtype=int)
    ordered=others[np.argsort(own_dist[others],kind="stable")]
    box=np.max(now[offense],axis=0)-np.min(now[offense],axis=0)
    row=[p[0],p[1],nr[owner],h[0],h[1],np.linalg.norm(h),advance[owner],
         gap[owner],box[0],box[1],np.mean(nr[others]),np.min(nr[others]),
         np.mean(gap[others]),np.sum(nr[others]<12),np.sum(nr[others]>22)]
    for j in defense[nearest[:3]]:
        relative=now[j]-p
        row.extend([relative[0],relative[1],own_dist[j],v[j,0],v[j,1],
                    (np.linalg.norm(past[j]-past[owner])-own_dist[j])/dt])
    for j in ordered:
        relative=now[j]-p
        axis=relative/max(own_dist[j],.4)
        fractions=np.clip((now[defense]-p)@axis/max(.4,own_dist[j]),.09,.91)
        lane=np.min(np.linalg.norm(now[defense]-(p+fractions[:,None]*relative),axis=1))
        closest_defender=defense[int(np.argmin(pair[j,defense]))]
        row.extend([relative[0],relative[1],own_dist[j],nr[j],now[j,1],v[j,0],v[j,1],advance[j],
                    gap[j],lane,np.min(pair[j,np.array([d for d in offense if d!=j])]),
                    float(np.dot(h,axis)),float(np.linalg.norm(v[j])),
                    float(np.linalg.norm(now[closest_defender]-p)),float(np.linalg.norm(v[closest_defender]))])
    return np.asarray(row,dtype=np.float32)


def recent_owner(g,i):
    if g.owner[i]>=0:
        return int(g.owner[i])
    prev=max(0,i-4)
    for j in range(i-1,prev-1,-1):
        if g.segment[j]!=g.segment[i] or g.time[i]-g.time[j]>.18:
            break
        if g.owner[j]>=0 and g.ball[i,2]<6.5 and np.linalg.norm(g.ball[i,:2]-g.pos[i,g.owner[j]])<4.5:
            return int(g.owner[j])
    return -1


def sample_game(g, labels):
    sampled=[]; vectors=[]; counters=Counter()
    event_rows=np.asarray([e["at"] for e in labels],dtype=int)
    for target in np.arange(g.time[0],g.time[-1],STEP):
        i=int(np.searchsorted(g.time,target,side="right")-1)
        counters["grid"]+=1
        if i<0 or target-g.time[i]>.09 or not g.live[i]:
            counters["noLiveFrame"]+=1
            continue
        owner=recent_owner(g,i)
        if owner<0:
            counters["noHandler"]+=1
            continue
        earlier=int(np.searchsorted(g.time,g.time[i]-.5,side="right")-1)
        if earlier<0 or g.segment[i]!=g.segment[earlier] or g.time[i]-g.time[earlier]>.65:
            counters["missingHistory"]+=1
            continue
        end=int(np.searchsorted(g.time,g.time[i]+HORIZON,side="left"))
        if end>=g.rows or g.segment[i]!=g.segment[end]:
            counters["horizonNotObservable"]+=1
            continue
        ids=np.flatnonzero(g.team[i]==g.team[i,owner])
        if len(ids)!=5 or not (np.isfinite(g.pos[i]).all() and np.isfinite(g.pos[earlier]).all()):
            counters["badFloorData"]+=1
            continue
        side=int(np.median(g.pos[i,ids,0])>47)
        attack_x=g.pos[i,ids,0] if side==0 else 94-g.pos[i,ids,0]
        x=g.pos[i,owner,0] if side==0 else 94-g.pos[i,owner,0]
        if np.median(attack_x)>42 or x>55:
            counters["unclearHalfCourt"]+=1
            continue
        k=int(np.searchsorted(event_rows,i,side="right"))
        event=labels[k] if k<len(labels) and event_rows[k]<=end and g.time[event_rows[k]]-g.time[i] <= HORIZON else None
        truth=LABELS.index(event["type"]) if event else 0
        sampled.append((i,owner,truth,k if event else -1))
        vectors.append(scale_features(g.pos[i],g.pos[earlier],g.team[i],owner,g.time[i]-g.time[earlier]))
    counters["scorable"]=len(sampled)
    return np.asarray(vectors,dtype=np.float32), np.asarray(sampled,dtype=int).reshape(-1,4), dict(counters)


def probs(values):
    a=np.exp(values-values.max(axis=-1,keepdims=True))
    return a/a.sum(axis=-1,keepdims=True)


def standard(x):
    mean=x.mean(axis=0); spread=x.std(axis=0).clip(.10)
    return mean,spread


def encoded(model,x):
    x=np.clip((x-model["mean"])/model["spread"],-6,6)
    for i, layer in enumerate(model["layers"]):
        x=x@np.asarray(layer["weight"])+layer["bias"]
        if i<len(model["layers"])-1:
            x=np.maximum(x,0)
    return probs(x)


def linear_model(x,y,balance,alpha):
    mean,spread=standard(x)
    z=np.c_[np.clip((x-mean)/spread,-6,6),np.ones(len(x))]
    target=np.eye(len(LABELS))[y]
    count=np.bincount(y,minlength=len(LABELS)).clip(1)
    weights=(count.mean()/count)**balance
    row_weight=weights[y]
    row_weight=row_weight/row_weight.sum()
    def objective(param):
        w=param.reshape(z.shape[1],len(LABELS))
        p=probs(z@w)
        loss=-np.sum(row_weight*np.log(np.maximum(1e-13,p[np.arange(len(y)),y])))+.5*alpha*np.sum(w[:-1]**2)
        grad=z.T@((p-target)*row_weight[:,None]);grad[:-1]+=alpha*w[:-1]
        return loss,grad.ravel()
    result=minimize(objective,np.zeros(z.shape[1]*len(LABELS)),method="L-BFGS-B",jac=True,options={"maxiter":100})
    w=result.x.reshape(z.shape[1],len(LABELS))
    return {"architecture":"linear","mean":mean.tolist(),"spread":spread.tolist(),
            "layers":[{"weight":w[:-1].tolist(),"bias":w[-1].tolist()}]}


def mlp_model(x,y,device):
    import torch
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    mean,spread=standard(x)
    z=torch.from_numpy(np.clip((x-mean)/spread,-6,6)).to(device)
    yy=torch.tensor(y,dtype=torch.long,device=device)
    count=np.bincount(y,minlength=len(LABELS)).clip(1)
    weights=torch.tensor((count.mean()/count)**.57,dtype=torch.float32,device=device)
    net=torch.nn.Sequential(torch.nn.Linear(z.shape[1],48),torch.nn.ReLU(),torch.nn.Dropout(.12),
                            torch.nn.Linear(48,24),torch.nn.ReLU(),torch.nn.Linear(24,len(LABELS))).to(device)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.05)
    for _ in range(42):
        for i in range(0,len(z),160):
            optimizer.zero_grad()
            loss=torch.nn.functional.cross_entropy(net(z[i:i+160]),yy[i:i+160],weight=weights)
            loss.backward(); optimizer.step()
    layers=[{"weight":m.weight.detach().cpu().numpy().T.tolist(),"bias":m.bias.detach().cpu().tolist()}
            for m in net if isinstance(m,torch.nn.Linear)]
    return {"architecture":"mlp","mean":mean.tolist(),"spread":spread.tolist(),"layers":layers}


def report(y,pred,confidence=None):
    matrix=np.zeros((len(LABELS),len(LABELS)),dtype=int)
    np.add.at(matrix,(y,pred),1)
    by={}
    for i,label in enumerate(LABELS):
        n=int(matrix[i].sum()); found=int(matrix[:,i].sum()); tp=int(matrix[i,i])
        precision=tp/found if found else 0
        recall=tp/n if n else 0
        by[label]={"support":n,"predicted":found,"truePositive":tp,"precision":precision,"recall":recall,
                   "f1":2*precision*recall/(precision+recall) if precision+recall else 0}
    return {"samples":len(y),"accuracy":float(np.mean(y==pred)),"macroF1":float(np.mean([m["f1"] for m in by.values()])),
        "balancedAccuracy":float(np.mean([m["recall"] for m in by.values()])),"confusion":matrix.tolist(),"byClass":by,
        **({"meanWinningScore":float(np.mean(confidence))} if confidence is not None else {})}


def geometry(x):
    # Basketball rules-only baseline. Thresholds do not depend on holdout outcomes.
    y=np.zeros(len(x),dtype=int)
    for i,row in enumerate(x):
        p,range_ft,speed,advance,guard=row[:2],row[2],row[5],row[6],row[7]
        mates=row[33:].reshape(4,15)
        speed_neighbor=(mates[:,2]<5.8)&(mates[:,12]<4.2)&(mates[:,13]<4.9)
        if advance>5.8 and 12<range_ft<32 and speed>7.5:
            y[i]=2
        elif speed>4.4 and guard<6.1 and np.any(speed_neighbor):
            y[i]=3
        elif range_ft<12 and speed<5.5 and guard>2.7:
            y[i]=4
        elif np.max(mates[:,8])>6 and 5.8<guard<10:
            y[i]=1
    return y


def write(out,name,value):
    (out/name).write_text(json.dumps(value,allow_nan=False,separators=(",",":"))+"\n")


def raw_key(path):
    with path.open() as source:
        head=source.read(2400)
    m=re.search(r'"gamedate"\s*:\s*"([^"]+)"',head)
    if not m:
        raise ValueError(f"No game date in {path}.")
    return m.group(1),path.stem


def dataset(path,out):
    g=load(path,out/"cache"/(path.stem+".npz"))
    e=events(g); x,rows,stats=sample_game(g,e)
    print(path.stem,len(rows),"samples",dict(Counter(p["type"] for p in e)),dict(Counter(LABELS[i] for i in rows[:,2])),flush=True)
    return g,e,x,rows,stats


def event_summary(sets, forecasts):
    eligible={label:set() for label in LABELS[1:]}
    caught={label:set() for label in LABELS[1:]}
    all_counts=Counter()
    for (g,e,_,rows,_),pred in zip(sets,forecasts):
        all_counts.update(item["type"] for item in e)
        for (_,_,truth,index),p in zip(rows,pred):
            if index<0: continue
            label=LABELS[truth]; key=(g.game_id,int(index))
            eligible[label].add(key)
            if truth==p: caught[label].add(key)
    return {label:{"allProxyEvents":all_counts[label],"withEligibleCutoff":len(eligible[label]),"calledAtSomeEligibleCutoff":len(caught[label]),
        "recallOnEligible":len(caught[label])/len(eligible[label]) if eligible[label] else None} for label in LABELS[1:]}


def replays(sets,forecast,out):
    groups={}
    for (g,e,_,rows,_),p in zip(sets,forecast):
        for m,(i,owner,truth,event_id) in enumerate(rows):
            old=int(np.searchsorted(g.time,g.time[i]-4.0)); end=int(np.searchsorted(g.time,g.time[i]+4.0))
            if end>=g.rows or g.segment[old]!=g.segment[i] or g.segment[end]!=g.segment[i]:
                continue
            guess=int(p[m].argmax()); hit=truth==guess
            lead=e[event_id]["time"]-float(g.time[i]) if event_id>=0 else .95
            buckets=groups.setdefault((LABELS[truth],hit),[])
            score=(g.game_id!="0021500468",abs(lead-.95),-float(np.max(p[m])))
            buckets.append((score,g,e,i,owner,truth,event_id,old,end,p[m]))
    result=[]; used=set()
    for label in LABELS[1:]+LABELS[:1]:
        for correct in (True,False):
            count=0
            for item in sorted(groups.get((label,correct),[]),key=lambda z:z[0]):
                _,g,e,i,owner,truth,eid,old,end,scores=item
                if (g.game_id,eid) in used and eid>=0: continue
                if any(clip["gameId"]==g.game_id and abs(clip["archiveTime"]-g.time[i])<5 for clip in result):
                    continue
                used.add((g.game_id,eid));count+=1
                lineup=g.ids[i]
                teams=[g.players[int(pid)]["team"] for pid in lineup]
                tr=lambda k: round(float(g.time[k]-g.time[i]),3)
                frames=[]
                for j in sorted(set(range(old,end+1,2))|{int(i),int(e[eid]["at"]) if eid>=0 else int(i)}):
                    hand=recent_owner(g,j)
                    frames.append({"t":tr(j),"clock":round(float(g.clock[j]),2),"ball":g.ball[j].round(3).astype(float).tolist(),
                        "players":g.pos[j].round(3).astype(float).tolist(),"handler":str(int(lineup[hand])) if hand>=0 else None,
                        "offense":teams[hand] if hand>=0 else None})
                event={k:e[eid][k] for k in ("type","actors","evidence")} if eid>=0 else None
                if event: event["time"]=tr(e[eid]["at"])
                result.append({"id":f"{g.game_id}-{i}","gameId":g.game_id,"quarter":int(g.quarter[i]),
                    "clock":round(float(g.clock[i]),2),"cutoffTime":0,"archiveTime":round(float(g.time[i]),3),
                    "truth":LABELS[truth],"prediction":LABELS[int(scores.argmax())],"probabilities":dict(zip(LABELS,map(float,scores))),
                    "correct":correct,"players":[{"id":str(int(pid)),"name":g.players[int(pid)]["name"],"team":team}
                      for pid,team in zip(lineup,teams)],"frames":frames,"event":event})
                if count>=3: break
    write(out,"replays.json",{"schemaVersion":1,"horizonSeconds":HORIZON,"labels":LABELS,"clips":result})
    print("Held-out replay clips",len(result),dict(Counter((c["truth"],c["correct"]) for c in result)),flush=True)


def train(args):
    paths=sorted((p for p in args.tracking.glob("*.json") if re.fullmatch(r"[0-9]{10}",p.stem)),key=raw_key)
    if len(paths)<3:
        raise ValueError("Provide at least three complete SportVU game files.")
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    n=max(1,min(len(paths)-1,math.floor(.60*len(paths))))
    fitting=[dataset(p,out) for p in paths[:n]]
    x=np.vstack([s[2] for s in fitting]);y=np.concatenate([s[3][:,2] for s in fitting])
    if n>1:
        val=np.r_[np.zeros(sum(len(s[3]) for s in fitting[:-1]),dtype=bool),np.ones(len(fitting[-1][3]),dtype=bool)]
    else:
        g,_,_,rows,_=fitting[0];val=g.quarter[rows[:,0]]==g.quarter[rows[:,0]].max()
    factories={"linear-natural":lambda a,b:linear_model(a,b,0,.012),
               "linear-balanced":lambda a,b:linear_model(a,b,.60,.025),
               "mlp-balanced":lambda a,b:mlp_model(a,b,args.device)}
    validation={}
    for name,fit in factories.items():
        model=fit(x[~val],y[~val]); predictions=encoded(model,x[val])
        validation[name]=report(y[val],predictions.argmax(axis=1))
        print(name,"train-only validation",validation[name]["macroF1"],flush=True)
    best=max(validation,key=lambda k:validation[k]["macroF1"])
    model=factories[best](x,y)
    model.update({"model":best,"labels":LABELS,"horizonSeconds":HORIZON,"seed":SEED,
                  "trainingGames":[s[0].game_id for s in fitting]})
    write(out,"fitted.json",model)
    lock=hashlib.sha256((out/"fitted.json").read_bytes()).hexdigest()
    print("Locked",best,lock,flush=True)

    testing=[dataset(p,out) for p in paths[n:]]
    predictions=[encoded(model,s[2]) for s in testing]
    calls=[p.argmax(axis=1) for p in predictions]
    actual=np.concatenate([s[3][:,2] for s in testing]); called=np.concatenate(calls); xx=np.vstack([s[2] for s in testing])
    majority=int(np.bincount(y).argmax())
    empirical=np.bincount(y,minlength=len(LABELS))/len(y)
    result={"taxonomy":LABELS,"horizonSeconds":HORIZON,"stepSeconds":STEP,"trainingGames":model["trainingGames"],
      "holdoutGames":[s[0].game_id for s in testing],"trainValidation":validation,"fittedModel":best,
      "fittedSha256":lock,"pooled":report(actual,called,np.concatenate([a.max(axis=1) for a in predictions])),
      "baselines":{"trainMajority":report(actual,np.full(len(actual),majority)),
        "geometry":report(actual,geometry(xx)),
        "trainFrequencyExpectedAccuracy":float(np.mean(empirical[actual]))},
      "eventRecall":event_summary(testing,calls),
      "byGame":{s[0].game_id:{"report":report(s[3][:,2],call),"coverage":s[4],
        "proxyEvents":dict(Counter(item["type"] for item in s[1]))} for s,call in zip(testing,calls)}}
    audit=[]
    for (g,e,_,rows,_),p in zip(testing,predictions):
        for j,(i,owner,truth,index) in enumerate(rows):
            item=e[index] if index>=0 else None
            audit.append({"gameId":g.game_id,"quarter":int(g.quarter[i]),"t":round(float(g.time[i]),3),
                "clock":round(float(g.clock[i]),2),"handler":str(int(g.ids[i,owner])),"truth":LABELS[truth],
                "prediction":LABELS[int(p[j].argmax())],"scores":p[j].tolist(),
                "leadSeconds":round(item["time"]-g.time[i],3) if item else None})
    write(out,"metrics.json",result)
    write(out,"predictions.json",audit)
    replays(testing,predictions,out)
    print("Pooled",result["pooled"]["samples"],result["pooled"]["accuracy"],result["pooled"]["macroF1"],flush=True)


def inference(doc,weights):
    cut=float(doc.get("cutoffTime",0))
    frames=sorted([f for f in doc["frames"] if f["t"]<=cut],key=lambda f:f["t"])
    if len(frames)<2 or cut-frames[-1]["t"]>.15:
        raise ValueError("Provide a current frame and at least one earlier frame.")
    current=frames[-1]
    previous=min(frames[:-1],key=lambda f:abs(current["t"]-.5-f["t"]))
    dt=current["t"]-previous["t"]
    if not .30<=dt<=.95:raise ValueError("Prediction history must be 0.30–0.95 seconds.")
    if isinstance(doc.get("players"),list):
        ids=[str(p["id"]) for p in doc["players"]]
        teams=[p["team"] for p in doc["players"]]
    else:
        ids=list(map(str,doc["offense"]+doc["defense"]));teams=[0]*5+[1]*5
    handler=str(current.get("handler",doc.get("handler")))
    if handler not in ids or len(set(ids))!=10:
        raise ValueError("Provide an observed cutoff handler and ten unique player IDs.")
    def floor(row):
        positions=row["players"]
        value=np.asarray([positions[k] for k in ids] if isinstance(positions,dict) else positions,dtype=float)
        if value.shape!=(10,2) or not np.isfinite(value).all() or np.any(value < [-2,-2]) or np.any(value > [96,52]):
            raise ValueError("Provide all ten finite court positions in feet.")
        return value
    x=scale_features(floor(current),floor(previous),teams,ids.index(handler),dt)
    from hybrid import infer
    scores=infer(weights,x[None])[0]
    return {"horizonSeconds":HORIZON,"prediction":LABELS[int(scores.argmax())],"probabilities":dict(zip(LABELS,map(float,scores))),
            "handler":handler,"inputEndTime":current["t"]}


def main():
    cli=argparse.ArgumentParser(description=__doc__);sub=cli.add_subparsers(dest="command",required=True)
    t=sub.add_parser("train");t.add_argument("--tracking",type=Path,required=True);t.add_argument("--out",type=Path,required=True)
    t.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p=sub.add_parser("predict");p.add_argument("--weights",type=Path,required=True);p.add_argument("--input",type=Path,required=True)
    args=cli.parse_args()
    if args.command=="train":train(args)
    else:print(json.dumps(inference(json.loads(args.input.read_text()),json.loads(args.weights.read_text())),indent=2))


if __name__=="__main__":main()
