#!/usr/bin/env python3
"""Render the READ Azure holdout demo using abstract tracking diagrams."""
import argparse
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw

from common import BOLD, DIN, SANS, ffmpeg_path, mux_score, video_writer
from playbook import BG, DIM, EDGE, H, SOFT, SUN, TEXT, W, FPS, SECONDS
from playbook import base_court, logo, nearest, pill, rule, ticks, trace, word
from score import make_score

REPORTS=Path(__file__).resolve().parents[1]/"reports"
CASES=[
    ("0021500513-66062",0,2.35,4.1,7.65,"kick_out","kick_out", "23.1 ft"),
    ("0021500492-16761",7.65,9.25,10.75,14.5,"other","screen", "1.8 ft"),
]
LABELS={"kick_out":"KICK-OUT", "screen":"SCREEN", "other":"OTHER"}


def load(replay_json,metrics_json):
    replays=json.loads(replay_json.read_text())
    metrics=json.loads(metrics_json.read_text())
    if replays.get("exampleOnly") or replays["horizonSeconds"]!=1.5 or replays["labels"]!=metrics["labels"]:
        raise ValueError("Expected a matched pair of 1.5-second tactical holdout reports.")
    hold=metrics["holdout"]
    lookup={c["id"]:c for c in replays["clips"]}
    examples=[]
    for ident,_,_,_,_,prediction,truth,distance in CASES:
        clip=lookup[ident]
        event=clip["event"]
        if (clip["gameId"] not in hold["games"] or clip["prediction"]!=prediction
                or clip["truth"]!=truth or clip["correct"]!=(prediction==truth)
                or event["type"]!=truth or distance not in event["evidence"]):
            raise ValueError(f"Unexpected provenance or event for {ident}")
        actors=event["actors"]
        clip["_times"]=[f["t"] for f in clip["frames"]]
        clip["_indexes"]={p["id"]:i for i,p in enumerate(clip["players"])}
        at_cut=nearest(clip["frames"],clip["_times"],0)
        if abs(at_cut["t"])>1e-6:
            raise ValueError(f"Missing exact cutoff frame for {ident}")
        clip["_flip"]=np.median([p[0] for p in at_cut["players"] if p is not None])>47
        clip["_distance"]=distance
        roles=("PASSER","RECEIVER") if truth=="kick_out" else ("HANDLER","SCREENER","DEFENDER")
        by_id=dict(zip(actors,roles))
        clip["players"]=[dict(p,name=by_id.get(p["id"],f"PLAYER-{i+1}")) for i,p in enumerate(clip["players"])]
        examples.append(clip)
    aggregate=hold["aggregate"]
    named=[r for label,r in aggregate["classes"].items() if label!="other"]
    data=dict(
        games=len(hold["games"]), windows=aggregate["samples"],
        accuracy=aggregate["accuracy"], baseline=hold["majorityBaseline"]["accuracy"],
        calls=sum(r["predicted"] for r in named), matches=sum(r["correct"] for r in named),
    )
    return examples,data


def header(d,tag):
    logo(d)
    word(d,1026,64,tag,25,DIN,DIM,align="right",spacing=1.4,max_width=560)
    rule(d,54,111,1026)


def footer(d,t):
    rule(d,0,1344,W,EDGE,10)
    rule(d,0,1344,W*(t+1/FPS)/SECONDS,SUN,10)


def play(t,examples):
    ix=0 if t<CASES[0][4] else 1
    clip=examples[ix]
    _,start,freeze,reveal,stop,*_=CASES[ix]
    if t<freeze:
        phase=0
        frac=(t-start)/(freeze-start)
        clock=clip["historyTime"]*(1-frac)
    elif t<reveal:
        phase=1
        frac=(t-freeze)/(reveal-freeze)
        clock=0.
    else:
        phase=2
        frac=(t-reveal)/(stop-reveal)
        clock=min(1,frac/.84)*(clip["event"]["time"]+.85)
    frame=nearest(clip["frames"],clip["_times"],clock)
    im=base_court().copy()
    d=ImageDraw.Draw(im)
    header(d,f"AZURE TRAINING RUN   /   REPLAY {ix+1:02d}")
    trace(d,clip,frame,phase,t)
    pill(d,134,238,("RECORDED MOVEMENT","FORECAST LOCKED","TRACKING REVEAL")[phase],phase!=0)
    word(d,944,251,f"T {clock:+.2f}s",25,DIN,SUN if phase==1 else SOFT,align="right",spacing=1.4)
    if phase==0:
        title="CAN AI READ THE NEXT PLAY?" if ix==0 else "SAME MODEL. NEW PLAY."
        word(d,54,143,title,75,DIN,max_width=972)
        word(d,54,1087,"HALF A SECOND OF TRACKING",37,DIN,SUN,spacing=.9)
        word(d,54,1151,"Make your call before the freeze.",32,SANS,SOFT)
    elif phase==1:
        word(d,54,144,"THE MODEL'S CALL",74,DIN)
        word(d,54,1076,"NEXT 1.5 SECONDS",27,DIN,SUN,spacing=1.8)
        word(d,52,1119,LABELS[clip["prediction"]],102,DIN)
        if ix:
            word(d,299,1171,"No named action called",30,SANS,SOFT)
    else:
        happened=clock>=clip["event"]["time"]-.025
        word(d,54,144,"REPLAYING THE TRACKING",73,DIN,max_width=972)
        word(d,54,1079,"MODEL  /  "+LABELS[clip["prediction"]],25,DIN,DIM,spacing=1.3)
        if happened:
            word(d,1026,1079,f"LABEL AT  +{clip['event']['time']:.2f}s",25,DIN,SUN,
                 align="right",spacing=1.3)
            word(d,52,1116,"KICK-OUT TRACKED" if ix==0 else "POSSIBLE SCREEN MISSED",
                 77,DIN,TEXT if ix==0 else SUN,max_width=972)
            note=("The pass reaches a teammate 23.1 ft from the rim." if ix==0
                  else "The screener comes within 1.8 ft of the defender.")
            word(d,55,1200,note,30,SANS,SOFT,max_width=970)
        else:
            word(d,52,1116,"WATCH THE MOVEMENT",74,DIN,max_width=972)
    ticks(d,phase,frac)
    footer(d,t)
    return im


def benchmark(t,m):
    im=Image.new("RGB",(W,H),BG)
    d=ImageDraw.Draw(im)
    header(d,"FROZEN AZURE HOLDOUT")
    word(d,54,169,"THE BASELINE WON",102,DIN,max_width=974)
    word(d,54,297,f"{m['windows']:,} CUTOFFS   /   {m['games']} HELD-OUT GAMES",33,DIN,SOFT,
         spacing=1.2,max_width=970)
    start,bar_width=55,970
    for y,label,key,c in [
        (421,"MODEL ACCURACY","accuracy",TEXT),
        (590,'ALWAYS SAY “OTHER”',"baseline",SUN),
    ]:
        value=m[key]
        word(d,start,y,label,36,DIN,TEXT,spacing=1)
        word(d,1026,y-2,f"{value:.2%}",49,DIN,c,align="right")
        d.rectangle((start,y+67,start+bar_width,y+81),fill=EDGE)
        d.rectangle((start,y+67,start+bar_width*value,y+81),fill=c)
    rule(d,54,775,1026)
    word(d,54,836,f"{m['matches']:,} OF {m['calls']:,}",115,DIN,SUN,max_width=974)
    word(d,56,968,"named-action calls matched",38,BOLD)
    word(d,56,1034,f"{m['matches']/m['calls']:.2%} precision on named calls",31,SANS,SOFT)
    word(d,57,1205,"Tracking-based labels. Replays are selected examples.",28,SANS,DIM,max_width=969)
    footer(d,t)
    return im


def closing(t):
    im=Image.new("RGB",(W,H),BG)
    d=ImageDraw.Draw(im)
    logo(d,54,128,large=True)
    rule(d,54,243,1026)
    word(d,54,440,"WHAT WOULD YOU",119,DIN,max_width=971)
    word(d,50,566,"HAVE CALLED?",145,DIN,SUN,max_width=977)
    footer(d,t)
    return im


def main():
    cv2.setNumThreads(2)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replays",type=Path,default=REPORTS/"tactic-replays.json")
    parser.add_argument("--metrics",type=Path,default=REPORTS/"tactic.json")
    parser.add_argument("--output",type=Path,default=Path("READ-Azure.mp4"))
    parser.add_argument("--ffmpeg")
    parser.add_argument("--silent",action="store_true")
    parser.add_argument("--samples",type=Path)
    args=parser.parse_args()
    examples,data=load(args.replays,args.metrics)
    def render(t):
        if t<14.5:
            return play(t,examples)
        if t<22:
            return benchmark(t,data)
        return closing(t)
    if args.samples:
        args.samples.mkdir(parents=True,exist_ok=True)
        for t in (.5,3,6.8,8.5,10,13.7,17.2,23):
            im=render(t)
            im.thumbnail((360,450))
            im.save(args.samples/f"sample-{t:g}.jpg",quality=94)
        return
    ffmpeg=ffmpeg_path(args.ffmpeg)
    if not ffmpeg and not args.silent:
        raise SystemExit("Install FFmpeg with libx264 and AAC, or pass --silent.")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="read-azure-") as td:
        silent=args.output if args.silent else Path(td)/"silent.mp4"
        out=video_writer(silent,W,H,FPS,ffmpeg)
        try:
            for i in range(FPS*SECONDS):
                frame=np.asarray(render(i/FPS))
                out.write(cv2.cvtColor(frame,cv2.COLOR_RGB2BGR))
                if not i%150:
                    print(f"{i}/{FPS*SECONDS} frames",flush=True)
        finally:
            out.release()
        if not args.silent:
            score=Path(td)/"score.wav"
            make_score(score,"playbook")
            mux_score(ffmpeg,silent,score,args.output,SECONDS)


if __name__=="__main__":
    main()
