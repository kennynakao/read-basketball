"""Captured SportVU frames and transparent approximate basketball event labels."""
import json
from dataclasses import dataclass
from collections import Counter
from pathlib import Path
import numpy as np

LABELS = ("other", "pass", "drive", "screen", "shot")
RIMS = np.array([[5.25,25.], [88.75,25.]])
HORIZON = 1.5


@dataclass
class Game:
    game_id: str
    date: str
    players: dict
    time: np.ndarray
    quarter: np.ndarray
    clock: np.ndarray
    shot_clock: np.ndarray
    ids: np.ndarray
    pos: np.ndarray
    ball: np.ndarray
    team: np.ndarray
    segment: np.ndarray
    owner: np.ndarray
    live: np.ndarray

    @property
    def rows(self):
        return len(self.time)


def load(path, cached=None):
    if cached is not None and cached.is_file():
        with np.load(cached) as z:
            meta = json.loads(str(z["meta"]))
            return Game(meta["id"],meta["date"],{int(k):v for k,v in meta["players"].items()},
                        *(z[key] for key in ("time","quarter","clock","shot_clock","ids","pos","ball","team","segment","owner","live")))
    with path.open() as source:
        raw = json.load(source)
    roster = {}
    for side,key in enumerate(("home","visitor")):
        team=raw["events"][0][key]
        for player in team["players"]:
            roster[int(player["playerid"])]={"name":(player["firstname"]+" "+player["lastname"]).strip(),
                "team":team["abbreviation"],"side":side}
    date=raw["gamedate"]
    seen={}
    for event in raw["events"]:
        for row in event.get("moments") or []:
            if not row or len(row)!=6 or row[1] in seen or row[2] is None or not row[5] or len(row[5])!=11:
                continue
            seen[row[1]]=row
    del raw
    times=[]; periods=[]; clocks=[]; shot_clocks=[]; ids=[]; locations=[]; balls=[]
    for row in sorted(seen.values(),key=lambda r:r[1]):
        players=sorted((p for p in row[5] if p[1] in roster),key=lambda p:p[1])
        ball=next((b[2:5] for b in row[5] if b[1]==-1),None)
        if len(players)!=10 or ball is None or any(c is None for c in ball) or any(c is None for p in players for c in p[2:4]):
            continue
        times.append(row[1]); periods.append(row[0]);clocks.append(row[2]);shot_clocks.append(row[3])
        ids.append([p[1] for p in players]); locations.append([p[2:4] for p in players]);balls.append(ball)
    del seen
    t=np.asarray(times,dtype=np.float64); t=(t-t[0])/1000
    q=np.asarray(periods,dtype=np.int8)
    c=np.asarray(clocks,dtype=np.float32)
    sc=np.asarray(shot_clocks,dtype=np.float32)
    coordinates=np.asarray(locations,dtype=np.float32)
    ball=np.asarray(balls,dtype=np.float32)
    ids=np.asarray(ids,dtype=np.int32)
    team=np.asarray([[roster[p]["side"] for p in row] for row in ids],dtype=np.int8)
    dt=np.diff(t)
    change=np.any(ids[1:]!=ids[:-1],axis=1)|(q[1:]!=q[:-1])|(dt>.17)|(np.diff(c)>.17)|(np.diff(c)<-.32)
    segment=np.cumsum(np.r_[True,change])
    dist=np.linalg.norm(coordinates-ball[:,None,:2],axis=2)
    o=np.argsort(dist,axis=1)[:,:2]
    best=np.take_along_axis(dist,o,axis=1)
    owner=np.where((best[:,0]<=3.1)&(best[:,1]-best[:,0]>=.29)&(ball[:,2]<=8.5),o[:,0],-1).astype(np.int8)
    i=np.arange(len(t)); prev=np.maximum(0,i-5)
    clock_delta=c[prev]-c[i]
    live=(segment[i]==segment[prev])&(clock_delta>=.10)&(abs(clock_delta-(t[i]-t[prev]))<=.16)&np.isfinite(sc)&(sc>=0)&(sc<=24.4)
    game=Game(path.stem,date,roster,t,q,c,sc,ids,coordinates,ball,team,segment,owner,live)
    if cached is not None:
        cached.parent.mkdir(parents=True,exist_ok=True)
        np.savez(cached,meta=json.dumps({"id":game.game_id,"date":date,"players":roster}),**{
            key:getattr(game,key) for key in ("time","quarter","clock","shot_clock","ids","pos","ball","team","segment","owner","live")})
    return game


def control(g):
    # Gap bridging is used by the offline labeler only. Inference uses owner as of the cutoff.
    stints=[]
    for i in np.flatnonzero(g.owner>=0):
        o=int(g.owner[i])
        if stints and o==stints[-1][0] and g.segment[i]==g.segment[stints[-1][2]] and g.time[i]-g.time[stints[-1][2]]<=.23:
            stints[-1][2]=i
        else:
            stints.append([o,i,i])
    return [s for s in stints if g.time[s[2]]-g.time[s[1]]>=.14]


def row_event(g, kind, at, actors, info):
    return {"type":kind,"at":int(at),"time":float(g.time[at]),"actors":[str(int(g.ids[at,x])) for x in actors],"evidence":info}


def passes(g, stints):
    results=[]
    for (handler,first,last),(target,catch,_) in zip(stints,stints[1:]):
        if g.segment[last]!=g.segment[catch] or handler==target or g.team[last,handler]!=g.team[catch,target] or not g.live[last]:
            continue
        t=g.time[catch]-g.time[last]
        travel=g.ball[catch,:2]-g.ball[last,:2]
        span=float(np.linalg.norm(travel))
        if not (.11<=t<=1.12 and 5.5<=span<=58 and span/t>=14 and .07<=g.clock[last]-g.clock[catch]<=t+.18):
            continue
        flight=g.ball[last:catch+1]
        if np.max(flight[:,2])>10.6:
            continue
        aim=travel/span
        rel=flight[:,:2]-flight[0,:2]
        if np.min(np.diff(rel@aim)) < -1.3 or np.max(abs(rel@np.array([-aim[1],aim[0]])))>max(3.5,.19*span):
            continue
        if any(np.min(np.linalg.norm(flight[flight[:,2]>8,:2]-rim,axis=1),initial=np.inf)<2.4 for rim in RIMS):
            continue
        onset=last
        for j in range(last-1,max(first,last-8)-1,-1):
            delta=(g.ball[j+1,:2]-g.ball[j,:2])-(g.pos[j+1,handler]-g.pos[j,handler])
            if float(delta@aim)<11.5*(g.time[j+1]-g.time[j]):
                break
            onset=j
        results.append(row_event(g,"pass",onset,[handler,target],
            f"{span:.0f} ft of directed ball travel to a teammate with stable control."))
    return results


def shot_events(g):
    result=[]; last=-9
    rises=np.flatnonzero((g.ball[1:,2]>=8.0)&(g.ball[:-1,2]<8.0))+1
    for j in rises:
        if not g.live[j] or g.time[j]-last<.60:
            continue
        end=int(np.searchsorted(g.time,g.time[j]+1.40))
        samples=np.arange(j,end)
        samples=samples[g.segment[samples]==g.segment[j]]
        if len(samples)<5:
            continue
        height=g.ball[samples,2]
        rim_distance=np.linalg.norm(g.ball[samples,None,:2]-RIMS[None],axis=2)
        error=np.hypot(rim_distance,.82*(height[:,None]-10))
        choose=np.unravel_index(int(np.argmin(error[2:])),error[2:].shape)
        bottom=int(choose[0])+2; side=choose[1]
        if error[bottom,side]>4.1 or height[:bottom+1].max()<9.8 or rim_distance[0,side]-rim_distance[bottom,side]<-1:
            continue
        if np.argmax(height[:min(len(height),bottom+7)])>bottom+5:
            continue
        start=j-1
        for k in range(j-2,max(0,j-9)-1,-1):
            if g.segment[k]!=g.segment[j] or g.ball[k,2]<3.5 or g.ball[k+1,2]-g.ball[k,2]<.14:
                break
            start=k
        nearby=np.linalg.norm(g.pos[start]-g.ball[start,:2],axis=1)
        handler=int(np.argmin(nearby))
        if nearby[handler]>4.1:
            continue
        result.append(row_event(g,"shot",start,[handler],"Rising ball trajectory approaching rim height."))
        last=float(g.time[start])
    return result


def movement_events(g, stints):
    drives=[]; screens=[]; last_drive=-8; last_screen=-8
    rim_distance=np.linalg.norm(g.pos[:,:,None,:]-RIMS[None,None],axis=3)
    time=g.time
    for owner,first,last in stints:
        if time[last]-time[first]<.44:
            continue
        for i in range(first,last-3,4):
            if not g.live[i]:
                continue
            team=g.team[i,owner]
            mates=np.flatnonzero(g.team[i]==team); defense=np.flatnonzero(g.team[i]!=team)
            side=int(np.median(g.pos[i,mates,0])>=47)
            at=g.pos[i,owner]
            if time[i]-last_drive>1.30 and 14<=rim_distance[i,owner,side]<=34:
                far=int(np.searchsorted(time,time[i]+1.35))
                stop=min(last+1,far)
                if i+8<stop:
                    near=float(rim_distance[i,owner,side])
                    earlier=np.arange(i+7,stop)
                    reductions=near-rim_distance[earlier,owner,side]
                    possible=(reductions>=7.7)&(rim_distance[earlier,owner,side]<13.5)&(reductions/(time[earlier]-time[i])>=6)
                    if np.any(possible):
                        j=int(earlier[np.flatnonzero(possible)[0]])
                        drives.append(row_event(g,"drive",i,[owner],
                            f"Ball handler closed from {near:.0f} to {rim_distance[j,owner,side]:.0f} ft of the rim."))
                        last_drive=float(time[i])
            if time[i]-last_screen<1.20:
                continue
            pre=max(first,i-6); post=min(last,i+9)
            if i-pre<3 or post-i<6:
                continue
            start=g.pos[pre,owner]; end=g.pos[post,owner]; travel=end-start
            span=float(np.linalg.norm(travel))
            if span<3.5:
                continue
            initial=np.linalg.norm(g.pos[pre,defense]-start,axis=1)
            defender=int(defense[np.argmin(initial)]); gap=float(initial.min())
            if gap>6.7:
                continue
            after_gap=float(np.linalg.norm(g.pos[post,defender]-end))
            if after_gap-gap<.8 or float((end-g.pos[post,defender])@travel)<=0:
                continue
            for mate in mates:
                if mate==owner:
                    continue
                p=g.pos[i,mate]
                stable=np.linalg.norm(g.pos[post,mate]-g.pos[pre,mate])
                to_marker=float(np.linalg.norm(g.pos[i,defender]-p))
                relative=float((p-start)@travel/(span*span))
                line_distance=float(np.linalg.norm(p-(start+np.clip(relative,0,1)*travel)))
                if stable>3.15 or to_marker>3.75 or line_distance>3.5 or np.linalg.norm(at-p)>5 or np.linalg.norm(end-p)-np.linalg.norm(at-p)<.4:
                    continue
                onset=max(first,i-3)
                screens.append(row_event(g,"screen",onset,[owner,int(mate),defender],
                    f"Possible on-ball screen. Teammate within {to_marker:.1f} ft of defender during a close pass."))
                last_screen=float(time[onset])
                break
    return drives,screens


def events(g):
    stints=control(g)
    drive,screen=movement_events(g,stints)
    result=passes(g,stints)+drive+screen+shot_events(g)
    return sorted(result,key=lambda e:(e["at"],LABELS.index(e["type"])))
