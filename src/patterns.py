"""Forecast the first tracking-defined team pattern in the next 1.5 seconds."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from forecast import STEP, encoded, raw_key, recent_owner, scale_features, standard, write
from forecast_tracking import HORIZON, RIMS, control, load, movement_events, passes, row_event


LABELS = ("other", "handoff", "screen", "give_and_go", "kick_out", "reversal")
PRIORITY = ("give_and_go", "kick_out", "reversal", "handoff", "screen")
HISTORY = .5


def rim_for(g, at, owner):
    mates = g.team[at] == g.team[at, owner]
    return RIMS[int(np.median(g.pos[at, mates, 0]) >= 47)]


def same_team_exchange(g, sender, receiver, last, catch):
    return (sender != receiver and g.segment[last] == g.segment[catch]
            and g.team[last, sender] == g.team[catch, receiver] and g.live[last])


def exchanges(g, stints):
    """Recover catches by matching validated pass releases to contiguous stints."""
    found = defaultdict(list)
    for e in passes(g, stints):
        found[tuple(e["actors"])].append(e["at"])
    transfers, handoffs = [], []
    for n, ((a, first, last), (b, catch, _)) in enumerate(zip(stints, stints[1:])):
        if not same_team_exchange(g, a, b, last, catch):
            continue
        key = (str(g.ids[last, a]), str(g.ids[catch, b]))
        starts = found.get(key, ())
        k = int(np.searchsorted(starts, last, side="right") - 1)
        at = starts[k] if k >= 0 and starts[k] >= first else last
        dt = g.time[catch] - g.time[last]
        before = int(np.searchsorted(g.time, g.time[last] - .36))
        p, q = g.pos[last, a], g.pos[last, b]
        gap = float(np.linalg.norm(p - q))
        travel = float(np.linalg.norm(g.ball[catch,:2] - g.ball[last,:2]))
        close = g.pos[last:catch+1, a] - g.pos[last:catch+1, b]
        near = float(np.linalg.norm(close, axis=1).min())
        if (.03 <= dt <= .76 and .05 <= g.clock[last] - g.clock[catch] <= dt + .18
                and gap <= 5.3 and near <= 3.85 and travel <= 6.4
                and g.ball[last:catch+1, 2].max() <= 7.5 and g.segment[before] == g.segment[last]
                and max(np.linalg.norm(p - g.pos[before, a]),
                        np.linalg.norm(q - g.pos[before, b])) >= 1.25):
            handoffs.append(row_event(g, "handoff", at, [a,b],
                f"Close teammate exchange at {near:.1f} ft separation, with {travel:.1f} ft of ball travel."))
        elif k >= 0 and starts[k] >= first:
            transfers.append((n, a, b, at, catch))
    return transfers, handoffs


def opposite(y0, y1):
    lo, hi = sorted((y0, y1))
    return lo <= 17.5 and hi >= 32.5 and hi - lo >= 18


def pattern_events(g):
    stints = control(g)
    _, screens = movement_events(g, stints)
    transfers, handoffs = exchanges(g, stints)
    result = handoffs + screens
    for i, (n, a, b, at, catch) in enumerate(transfers):
        rim = rim_for(g, at, a)
        start, end = g.pos[at, a], g.pos[catch, b]
        d0, d1 = map(float, np.linalg.norm(np.stack((start,end)) - rim, axis=1))
        next_pass = transfers[i+1] if i+1 < len(transfers) else None
        if next_pass and next_pass[0] == n+1:
            _, _, c, again, final = next_pass
            dt = float(g.time[again] - g.time[at])
            if g.segment[final] == g.segment[at]:
                gain = d0 - float(np.linalg.norm(g.pos[final,a] - rim))
                if c == a and .34 <= dt <= 3.10 and gain >= 4 and d0 <= 36:
                    result.append(row_event(g, "give_and_go", at, [a,b],
                        f"Pass returned to the sender, who cut {gain:.1f} ft closer to the rim. Return launched {dt:.2f} s later."))
                    continue
                if c != a and .30 <= dt <= 2.35 and opposite(start[1],g.pos[final,c,1]):
                    reversal = (float(g.pos[final,c,1]), [a,b,c], "Two connected passes")
                else:
                    reversal = None
            else:
                reversal = None
        else:
            reversal = None
        if np.linalg.norm(g.ball[catch,:2] - g.ball[at,:2]) >= 11 and d0 <= 14 and d1 >= 20 and d1-d0 >= 7:
            result.append(row_event(g, "kick_out", at, [a,b],
                f"Near-rim to perimeter pass. Sender {d0:.1f} ft from rim and receiver {d1:.1f} ft away at catch."))
        elif opposite(start[1], end[1]):
            result.append(row_event(g, "reversal", at, [a,b],
                f"One pass across the offense between opposite wing bands, {abs(end[1]-start[1]):.1f} ft laterally."))
        elif reversal is not None:
            final_y, actors, action = reversal
            result.append(row_event(g, "reversal", at, actors,
                f"{action} moved the ball between opposite wing bands, {abs(final_y-start[1]):.1f} ft laterally."))
    return sorted(result, key=lambda e: (e["at"], PRIORITY.index(e["type"])))


def sample_game(g, events, step):
    """Build causal features first. Future geometry is used for outcome scoring only."""
    rows, x, excluded = [], [], Counter()
    ordered = np.asarray([e["at"] for e in events])
    for target in np.arange(g.time[0], g.time[-1], step):
        i = int(np.searchsorted(g.time, target, side="right") - 1)
        if target - g.time[i] > .09 or not g.live[i]:
            excluded["noLiveFrame"] += 1
            continue
        handler = recent_owner(g, i)
        if handler < 0:
            excluded["noHandler"] += 1
            continue
        old = int(np.searchsorted(g.time, g.time[i] - HISTORY, side="right") - 1)
        if old < 0 or g.segment[i] != g.segment[old] or g.time[i] - g.time[old] > .65:
            excluded["missingHistory"] += 1
            continue
        side = g.team[i]
        mate = side == side[handler]
        if mate.sum() != 5 or not (np.isfinite(g.pos[i]).all() and np.isfinite(g.pos[old]).all()):
            excluded["badFloorData"] += 1
            continue
        attack_x = g.pos[i,:,0].copy()
        if np.median(attack_x[mate]) >= 47:
            attack_x = 94 - attack_x
        if np.median(attack_x[mate]) > 42 or attack_x[handler] > 55:
            excluded["unclearHalfCourt"] += 1
            continue
        until = int(np.searchsorted(g.time, g.time[i] + HORIZON))
        if until >= g.rows or g.segment[i] != g.segment[until]:
            excluded["horizonNotObservable"] += 1
            continue
        k = int(np.searchsorted(ordered, i, side="right"))
        outcome = -1
        while k < len(events) and g.time[ordered[k]] - g.time[i] <= HORIZON:
            # A play calls an action by the team in control at the forecast instant.
            first_actor = int(events[k]["actors"][0])
            player = np.flatnonzero(g.ids[i] == first_actor)
            if len(player) and mate[player[0]]:
                outcome = k
                break
            k += 1
        truth = LABELS.index(events[outcome]["type"]) if outcome >= 0 else 0
        rows.append((i, handler, truth, outcome))
        x.append(scale_features(g.pos[i], g.pos[old], side, handler, g.time[i] - g.time[old]))
    excluded["scorable"] = len(rows)
    return np.asarray(x,dtype=np.float32).reshape(-1,93), np.asarray(rows,dtype=int).reshape(-1,4), dict(excluded)


def fit(x, y, balance, hidden):
    """Logistic fit on named geometry, optionally with fixed nonlinear features."""
    mean, spread = standard(x)
    z = np.clip((x - mean) / spread, -6, 6)
    layers = []
    if hidden:
        rng = np.random.default_rng(314)
        # Retain linear terms through paired ReLU features and add random interactions.
        projection = np.c_[np.eye(z.shape[1]), -np.eye(z.shape[1]),
                           rng.normal(0, 1/np.sqrt(z.shape[1]), (z.shape[1],hidden))]
        bias = np.r_[np.zeros(2*z.shape[1]), rng.uniform(-.8,.8,hidden)]
        z = np.maximum(z @ projection + bias, 0)
        layers.append({"weight": projection.tolist(), "bias": bias.tolist()})
    z = np.c_[z, np.ones(len(z))]
    counts = np.bincount(y, minlength=len(LABELS))
    weights = counts[y].astype(float) ** -balance
    weights /= weights.sum()
    target = np.eye(len(LABELS))[y]
    def objective(flat):
        w = flat.reshape(z.shape[1],len(LABELS))
        logits = z @ w
        log_norm = logsumexp(logits, axis=1)
        error = (np.exp(logits-log_norm[:,None])-target)*weights[:,None]
        loss = weights @ (log_norm-logits[np.arange(len(y)), y]) + .006*np.sum(w[:-1]**2)
        grad = z.T @ error
        grad[:-1] += .012*w[:-1]
        return loss, grad.ravel()
    start = np.zeros((z.shape[1],len(LABELS)))
    start[-1] = np.log((counts+.5)/(counts.sum()+.5*len(LABELS)))
    result = minimize(objective,start.ravel(),jac=True,method="L-BFGS-B",
                      options={"maxiter":105, "ftol":2e-7})
    w = result.x.reshape(start.shape)
    layers.append({"weight":w[:-1].tolist(),"bias":w[-1].tolist()})
    prior = (counts+.5)/(counts.sum()+.5*len(LABELS))
    return {"mean":mean.tolist(),"spread":spread.tolist(),"layers":layers,
            "classWeightExponent":balance,"hiddenFeatures":hidden,
            "empiricalClassPrior":dict(zip(LABELS,prior.tolist())),
            "optimization":{"iterations":int(result.nit),"converged":bool(result.success)}}


def report(y, pred):
    table = np.zeros((len(LABELS), len(LABELS)),dtype=int)
    np.add.at(table,(y,pred),1)
    per = {}
    for j, name in enumerate(LABELS):
        tp, support, calls = int(table[j,j]), int(table[j].sum()), int(table[:,j].sum())
        per[name] = {"support":support,"predicted":calls,"correct":tp,
                     "recall":tp/support if support else None,
                     "precision":tp/calls if calls else None,
                     "f1":2*tp/(support+calls) if support+calls else None}
    f1 = [v["f1"] for v in per.values() if v["support"]]
    named = [v["f1"] for name,v in per.items() if name != "other" and v["support"]]
    return {"samples":len(y),"accuracy":float(np.mean(y==pred)) if len(y) else None,
            "macroF1":float(np.mean(f1)) if f1 else None,"namedMacroF1":float(np.mean(named)) if named else None,
            "classes":per,"confusion":table.tolist()}


def clip(g, i, handler, scores, outcome, truth):
    start = int(np.searchsorted(g.time, g.time[i]-3.4))
    last = min(g.rows, int(np.searchsorted(g.time, g.time[i]+4)))
    old = int(np.searchsorted(g.time,g.time[i]-HISTORY,side="right")-1)
    selected = sorted({old, i, *(r for r in range(start,last,3) if g.segment[r]==g.segment[i])})
    players = [{"id":str(id_),**g.players[int(id_)]} for id_ in g.ids[i]]
    when = float(g.time[i])
    frames = []
    for r in selected:
        slot = recent_owner(g,r)
        frames.append({"t":float(g.time[r])-when,"clock":round(float(g.clock[r]),2),
            "ball": g.ball[r].round(3).tolist() if np.isfinite(g.ball[r]).all() else None,
            "players":(g.pos[r] if r in (old,i) else g.pos[r].round(3)).tolist(),
            "handler":players[slot]["id"] if slot>=0 else None,
            "offense":players[slot]["team"] if slot>=0 else None})
    event = ({**outcome, "time":round(outcome["time"]-when,4)} if outcome is not None else None)
    return {"id":f"{g.game_id}-{i}","gameId":g.game_id,"quarter":int(g.quarter[i]),
            "clock":float(g.clock[i]),"archiveTime":when,"cutoffTime":0,
            "historyTime":float(g.time[old])-when,"players":players,
            "offense":players[handler]["team"],"defense":next(p["team"] for p in players if p["team"]!=players[handler]["team"]),
            "handler":players[handler]["id"],"frames":frames,"truth":LABELS[truth],
            "prediction":LABELS[int(scores.argmax())],"correct":bool(int(scores.argmax())==truth),
            "probabilities":dict(zip(LABELS, scores.tolist())),"event":event}


def replay_pool(g, rows, scores, events):
    """Export confidence-ranked hits and misses separately by truth class."""
    result = []
    used = set()
    predicted = scores.argmax(axis=1)
    for label in range(len(LABELS)):
        for hit in (True, False):
            pool = np.flatnonzero((rows[:,2] == label) & ((predicted == label) == hit))
            for j in sorted(pool,key=lambda j:-float(scores[j].max())):
                r,h,t,e = rows[j]
                if e in used or any(abs(c["archiveTime"]-g.time[r]) < 1.5 for c in result):
                    continue
                if g.time[r] - g.time[np.searchsorted(g.segment, g.segment[r])] < .54:
                    continue
                result.append(clip(g,r,h,scores[j],events[e] if e>=0 else None,t))
                if e >= 0:
                    used.add(e)
                if sum(c["truth"] == LABELS[label] and c["correct"] == hit for c in result) == 2:
                    break
    return result


def prediction(doc, model):
    """Use the intake format shared with forecast.py and ignore frames after cutoff."""
    cut = float(doc.get("cutoffTime",0))
    frames = sorted((f for f in doc["frames"] if f["t"]<=cut),key=lambda f:f["t"])
    if len(frames)<2 or cut-frames[-1]["t"]>.15:
        raise ValueError("Provide a current frame and at least one earlier frame.")
    current = frames[-1]
    earlier = [f for f in frames[:-1] if current["t"]-.65-1e-9 <= f["t"] <= current["t"]-.5+1e-9]
    if not earlier:
        raise ValueError("Provide a snapshot 0.50 to 0.65 seconds before the current frame.")
    previous = earlier[-1]
    if isinstance(doc.get("players"),list):
        ids, teams = zip(*[(str(p["id"]),p["team"]) for p in doc["players"]])
    else:
        ids = tuple(map(str,doc["offense"]+doc["defense"]))
        teams = [0]*5+[1]*5
    handler = str(current.get("handler",doc.get("handler")))
    if handler not in ids or len(set(ids))!=10:
        raise ValueError("Provide an observed cutoff handler and ten unique player IDs.")
    def floor(row):
        points = row["players"]
        value = np.asarray([points[k] for k in ids] if isinstance(points,dict) else points,dtype=float)
        if value.shape != (10,2) or not np.isfinite(value).all():
            raise ValueError("Provide all ten finite court positions in feet.")
        return value
    x = scale_features(floor(current), floor(previous), teams, ids.index(handler), current["t"]-previous["t"])
    scores = encoded(model,x[None])[0]
    return {"prediction":LABELS[int(scores.argmax())],"probabilities":dict(zip(LABELS,scores.tolist())),
            "inputEndTime":current["t"],"horizonSeconds":HORIZON,"handler":handler}


def train(args):
    files = sorted(args.tracking.glob("*.json"),key=raw_key)
    if not 1 <= args.holdout < len(files):
        raise ValueError("Provide at least one training and one later holdout game.")
    split = len(files)-args.holdout
    train_files, test_files = files[:split], files[split:]
    if raw_key(train_files[-1])[0] >= raw_key(test_files[0])[0]:
        raise ValueError("Choose a holdout size whose date differs from the final training date.")
    args.out.mkdir(parents=True,exist_ok=True)
    def game(path):
        g = load(path,args.cache/(path.stem+".npz") if args.cache else None)
        labels = pattern_events(g)
        x, rows, counts = sample_game(g, labels, args.step)
        print(g.game_id, len(rows), "samples", dict(Counter(e["type"] for e in labels)), flush=True)
        return g, labels, x, rows, counts
    vectors, outcomes, scopes, training_counts = [], [], [], {}
    for path in train_files:
        g, labels, x, rows, counts = game(path)
        vectors.append(x)
        outcomes.append(rows[:,2].copy())
        scopes.append(g.quarter[rows[:,0]])
        training_counts[g.game_id] = {"flow":counts,"proxyEvents":dict(Counter(e["type"] for e in labels))}
        del g, labels, rows
    x, y = np.concatenate(vectors), np.concatenate(outcomes)
    if len(vectors)>1:
        valid = np.arange(len(y)) >= len(y)-len(vectors[-1])
        fold = f"Last training game {train_files[-1].stem}"
    else:
        valid = scopes[0] == scopes[0].max()
        fold = f"Last quarter {int(scopes[0].max())} of {train_files[0].stem}"
    del vectors, outcomes, scopes
    if not valid.any() or valid.all():
        raise ValueError("The training-only validation split needs observations in both blocks.")
    trials = []
    for name, balance, hidden in (("linear",0,0),("balanced_linear",.58,0),("balanced_nonlinear",.58,96)):
        m = fit(x[~valid],y[~valid],balance,hidden)
        trial = report(y[valid],encoded(m,x[valid]).argmax(axis=1))
        trials.append((name,balance,hidden,trial))
        print(name, "training-only validation macro F1",trial["macroF1"],flush=True)
    name, balance, hidden, _ = max(trials,key=lambda t:t[3]["macroF1"])
    fitted = fit(x,y,balance,hidden)
    majority = int(np.bincount(y).argmax())
    fitted.update({"schemaVersion":1,"labels":LABELS,"horizonSeconds":HORIZON,"historySeconds":HISTORY,
                   "stepSeconds":args.step,"trainingGames":[p.stem for p in train_files],"modelType":name})
    write(args.out,"fitted.json",fitted)
    sha = hashlib.sha256((args.out/"fitted.json").read_bytes()).hexdigest()
    print("Frozen fit",sha,flush=True)
    del x,y
    by_game, audit, actual, called, gallery = {}, {}, [], [], []
    with (args.out/"predictions.jsonl").open("w") as log, (args.out/"events.jsonl").open("w") as event_log:
        for path in test_files:
            g, labels, x, rows, counts = game(path)
            truth = rows[:,2]
            scores = encoded(fitted,x)
            guess = scores.argmax(axis=1)
            result = report(truth,guess)
            by_game[g.game_id] = {"metrics":result,"flow":counts,"date":g.date}
            selected, successful = Counter(), Counter()
            for (r,h,t,e), predicted, score in zip(rows,guess,scores):
                selected[e] += 1
                successful[e] += int(t == predicted)
                log.write(json.dumps({"gameId":g.game_id,"frame":int(r),"archiveTime":float(g.time[r]),
                    "quarter":int(g.quarter[r]),"clock":float(g.clock[r]),"handler":str(g.ids[r,h]),
                    "truth":LABELS[t],"prediction":LABELS[predicted],"correct":bool(t==predicted),
                    "eventIndex":int(e) if e>=0 else None,
                    "eventLeadSeconds":labels[e]["time"]-float(g.time[r]) if e>=0 else None,
                    "probabilities":dict(zip(LABELS,score.tolist()))})+"\n")
            for k,e in enumerate(labels):
                stats = audit.setdefault(e["type"],Counter())
                stats["events"] += 1
                stats["eligible"] += selected[k]>0
                stats["calledAtLeastOnce"] += successful[k]>0
                event_log.write(json.dumps({"gameId":g.game_id,"eventIndex":k,
                    "eligibleCutoffs":selected[k],"correctCutoffs":successful[k],**e})+"\n")
            gallery.extend(replay_pool(g,rows,scores,labels))
            actual.append(truth.copy())
            called.append(guess)
            del g, x, rows, scores, labels
    actual, called = np.concatenate(actual),np.concatenate(called)
    report_data = {"schemaVersion":1,"labels":LABELS,"fittedSha256":sha,"training":training_counts,
        "validation":{"block":fold,"candidates":{n:r for n,_,_,r in trials},"selected":name},
        "holdout":{"games":by_game,"aggregate":report(actual,called),
                   "majorityBaseline":report(actual,np.full(len(actual),majority)),
                   "eventCoverage":{k:dict(v) for k,v in audit.items()}}}
    write(args.out,"metrics.json",report_data)
    gallery.sort(key=lambda c:(c["gameId"]!="0021500468",LABELS.index(c["truth"]),not c["correct"]))
    write(args.out,"replays.json",{"schemaVersion":1,"labels":LABELS,"horizonSeconds":HORIZON,"clips":gallery})
    print("Holdout", len(actual), "cutoffs",len(gallery),"replays", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command",required=True)
    trainer = command.add_parser("train")
    trainer.add_argument("--tracking",type=Path,required=True)
    trainer.add_argument("--out",type=Path,required=True)
    trainer.add_argument("--cache",type=Path)
    trainer.add_argument("--holdout",type=int,default=2)
    trainer.add_argument("--step",type=float,default=STEP)
    predictor = command.add_parser("predict")
    predictor.add_argument("--model",type=Path,required=True)
    predictor.add_argument("--input",type=Path,required=True)
    args = parser.parse_args()
    if args.command=="train":
        if args.step <= 0:
            parser.error("--step must be positive")
        train(args)
    else:
        print(json.dumps(prediction(json.loads(args.input.read_text()),json.loads(args.model.read_text()))))
