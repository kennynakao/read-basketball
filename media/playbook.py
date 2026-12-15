#!/usr/bin/env python3
"""Render a 25-second portrait video from held-out tactical forecasts and recorded tracking."""
import argparse
import bisect
from functools import lru_cache
import json
import math
from pathlib import Path
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common import BOLD, DIN, SANS, ffmpeg_path, mux_score, video_writer
from score import make_score

W, H, FPS, SECONDS = 1080, 1350, 30, 25
BG, COURT, PAINT = "#101114", "#17191d", "#1f2227"
EDGE, LINES, DIM = "#30333a", "#515762", "#858b98"
TEXT, SOFT, SUN = "#f8f8f5", "#cfd2d9", "#f9ed57"
NAMES = {"screen": "SCREEN", "kick_out": "KICK-OUT", "other": "OTHER"}
# The geometry and label are carried forward from exactly these exported examples.
CUTS = [
    ("0021500465-65339", 0, 2.35, 4.1, 7.65, "screen", "screen", "1.0 ft"),
    ("0021500468-20044", 7.65, 9.25, 10.75, 14.5, "kick_out", "kick_out", "25.9 ft"),
    ("0021500465-1698", 14.5, 16.1, 17.7, 22, "other", "screen", "1.9 ft"),
]
K, X, Y = 16.25, 540, 289


@lru_cache(maxsize=100)
def font(size, face):
    return ImageFont.truetype(face, size)


def word(draw, x, y, value, size, face=BOLD, fill=TEXT, align="left", spacing=0, max_width=None):
    while max_width and font(size, face).getlength(value)+spacing*max(0,len(value)-1)>max_width:
        size-=1
    f=font(size,face)
    if align=="right":
        x-=f.getlength(value)+spacing*max(0,len(value)-1)
    if not spacing:
        draw.text((x,y),value,font=f,fill=fill,anchor="lt")
    else:
        for letter in value:
            draw.text((x,y),letter,font=f,fill=fill,anchor="lt")
            x+=f.getlength(letter)+spacing


def rule(draw, x1, y, x2, color=EDGE, width=2):
    draw.line((x1,y,x2,y),fill=color,width=width)


def pill(draw, x, y, value, selected=False):
    w=font(25,DIN).getlength(value)+32
    draw.rounded_rectangle((x,y,x+w,y+39),radius=4,fill=SUN if selected else BG,outline=None if selected else LINES,width=1)
    word(draw,x+16,y+10,value,25,DIN,BG if selected else TEXT)


def nearest(frames,times,t):
    idx=bisect.bisect_left(times,t)
    if idx==0:
        return frames[0]
    if idx==len(times):
        return frames[-1]
    before,after=frames[idx-1],frames[idx]
    # Interpolation occurs only within the same visible segment. Freeze t=0 preserves the model cutoff.
    if t==0:
        return min((before,after),key=lambda f:abs(f["t"]))
    f=(t-before["t"])/(after["t"]-before["t"])
    if t<0 and after["t"]>0:
        return before
    def mix(a,b):
        return [p+f*(q-p) for p,q in zip(a,b)] if a is not None and b is not None else a
    return dict(t=t, players=[mix(a,b) for a,b in zip(before["players"],after["players"])],
                ball=mix(before["ball"],after["ball"]), handler=before.get("handler"))


def xy(p, flip=False):
    x,y=p[:2]
    return (X+(25-y)*K,Y+(94-x)*K) if flip else (X+(y-25)*K,Y+x*K)


def on_court(p):
    return X-25*K<=p[0]<=X+25*K and Y<=p[1]<=Y+47*K


def disk(d,p,r,fill,outline=None,width=1):
    x,y=p
    d.ellipse((x-r,y-r,x+r,y+r),fill=fill,outline=outline,width=width)


def arc(d,p,r,start,end,c=LINES,width=2):
    x,y=p
    d.arc((x-r,y-r,x+r,y+r),start,end,fill=c,width=width)


@lru_cache(maxsize=1)
def base_court():
    im=Image.new("RGB",(W,H),BG)
    d=ImageDraw.Draw(im)
    corner1,corner2=xy((0,0)),xy((47,50))
    d.rectangle((corner1,corner2),fill=COURT,outline=LINES,width=2)
    d.rectangle((xy((0,17)),xy((19,33))),fill=PAINT,outline=LINES,width=2)
    for feet in (7,8,11,14):
        for side in (17,33):
            a=xy((feet,side))
            b=xy((feet,side+(-.65 if side==17 else .65)))
            d.line((a,b),fill=LINES,width=2)
    for xr,r,start,end in [(5.25,4,0,180),(19,6,0,180),(47,6,180,360)]:
        arc(d,xy((xr,25)),r*K,start,end)
    for mark in range(186,360,25):
        arc(d,xy((19,25)),6*K,mark,mark+10,c=EDGE)
    d.line((xy((4,22)),xy((4,28))),fill=SOFT,width=3)
    disk(d,xy((5.25,25)),.78*K,None,SOFT,width=2)
    theta=math.degrees(math.acos(22/23.75))
    arc(d,xy((5.25,25)),23.75*K,theta,180-theta,width=2)
    for side in (3,47):
        d.line((xy((0,side)),xy((5.25+math.sqrt(23.75**2-22**2),side))),fill=LINES,width=2)
    # Register marks are outside the playing area and do not imply information.
    for xx in (corner1[0],corner2[0]):
        for yy in (corner1[1],corner2[1]):
            d.line((xx-9,yy,xx+9,yy),fill=DIM,width=2)
            d.line((xx,yy-9,xx,yy+9),fill=DIM,width=2)
    return im


def logo(d,x=54,y=59,large=False):
    scale=1.6 if large else 1.
    for delta in (0,12):
        d.polygon([(x+(delta+a)*scale,y+b*scale) for a,b in ((0,27),(12,0),(20,0),(8,27))],fill=SUN)
    word(d,x+43*scale,y-1*scale,"READ",int(35*scale),DIN,spacing=2)
    word(d,x+120*scale,y-1*scale,"PLAYBOOK",int(35*scale),DIN,SOFT,spacing=2)


def heading(d,tag):
    logo(d)
    word(d,1026,64,tag,25,DIN,DIM,align="right",spacing=1.5)
    rule(d,54,110,1026)


def point_label(d,p,name,location,c=SUN):
    f=font(24,BOLD)
    w=f.getlength(name)+26
    x,y=p
    dx,dy=location
    bx=max(141,min(938-w,x+dx-(w if dx<0 else 0)))
    by=max(301,min(1010,y+dy-14))
    anchor=(bx+w if bx+w<x else bx if bx>x else x, by+14)
    d.line((p,anchor),fill=c,width=2)
    d.rounded_rectangle((bx,by,bx+w,by+35),radius=5,fill=BG,outline=c,width=1)
    word(d,bx+13,by+9,name,24,BOLD,c)


def path_line(d,points,ink,width=4,arrow=False):
    if len(points)<2:
        return
    d.line(points,fill=ink,width=width,joint="curve")
    if arrow and math.dist(points[0],points[-1])>=30:
        x,y=points[-1]
        q=next((p for p in reversed(points[:-1]) if math.dist((x,y),p)>13),points[0])
        a=math.atan2(y-q[1],x-q[0])
        d.polygon([(x,y)]+[(x-14*math.cos(a+z),y-14*math.sin(a+z)) for z in (-.52,.52)],fill=ink)


def trace(d,clip,frame,phase,wall_time):
    frames=clip["frames"]
    flip=clip["_flip"]
    players=clip["players"]
    event=clip["event"]
    show_event=phase==2 and frame["t"]>=event["time"]-.04
    actors=event["actors"] if show_event else []
    me=frame.get("handler")
    poses={}
    for i,pref in enumerate(players):
        p=frame["players"][i]
        if p is None:
            continue
        pos=xy(p,flip)
        if not on_court(pos):
            continue
        role=pref["id"]
        poses[role]=pos
        change=clip.get("historyTime",-.5)
        min_t=max(change if phase!=2 else 0,frame["t"]-(1.32 if show_event else .47))
        tail=[xy(f["players"][i],flip) for f in frames
              if min_t<=f["t"]<=frame["t"] and f["players"][i] is not None]
        tail=[p for p in tail if on_court(p)]+[pos]
        if role in actors:
            color=SUN if role==actors[0] else SOFT
        else:
            color=DIM if me==role else EDGE
        path_line(d,tail,color,4 if role in actors else 2)
    if show_event and event["type"]=="kick_out":
        tail=[xy(f["ball"],flip) for f in frames
              if event["time"]-.03<=f["t"]<=frame["t"] and f.get("ball")]
        if frame.get("ball"):
            tail.append(xy(frame["ball"],flip))
        path_line(d,[p for p in tail if on_court(p)],SUN,4,arrow=True)
    if show_event and event["type"]=="screen":
        lead=actors[1]
        freeze=nearest(frames,clip["_times"],event["time"]+.22)
        p=freeze["players"][clip["_indexes"][lead]]
        if p:
            q=xy(p,flip)
            disk(d,q,34+4*math.sin(wall_time*8),None,SUN,2)
    for player in players:
        role=player["id"]
        if role not in poses:
            continue
        p=poses[role]
        if player["team"]==clip["offense"]:
            disk(d,p,14 if role==me else 11,SUN if role==me else TEXT,BG,2)
            if role==me:
                disk(d,p,21,None,SUN,2)
            if show_event and role==actors[-1] and event["type"]=="kick_out":
                disk(d,p,19,None,SUN,2)
        else:
            x,y=p
            for side in (-1,1):
                d.line(((x-9,y-side*9),(x+9,y+side*9)),fill=SOFT if role in actors else DIM,width=3)
    if frame.get("ball"):
        p=xy(frame["ball"],flip)
        if on_court(p):
            disk(d,p,6,SUN,BG,1)
    if show_event:
        if event["type"]=="screen":
            labels=[(actors[0],"BALL HANDLER",(-38,65)),(actors[1],"SCREENER",(44,-37))]
        else:
            labels=[(actors[0],"PASSER",(-46,-53)),(actors[1],"RECEIVER",(23,65))]
        for role,label,offset in labels:
            if role in poses:
                name=players[clip["_indexes"][role]]["name"].split()[-1].upper()
                point_label(d,poses[role],name,offset,SUN if label!="SCREENER" else TEXT)


def ticks(d,phase,progress):
    for i,title in enumerate(("WATCH","FORECAST","REVEAL")):
        x=54+i*332
        rule(d,x,1268,x+310,DIM if i<phase else EDGE,3)
        if i==phase:
            rule(d,x,1268,x+max(4,int(310*progress)),SUN,3)
        word(d,x,1287,title,22,DIN,SUN if i==phase else DIM,spacing=2)


def short_name(clip,index):
    role=clip["event"]["actors"][index]
    return clip["players"][clip["_indexes"][role]]["name"].split()[-1]


def legend(data,cut):
    if data["type"]=="screen":
        return f"{short_name(cut,1)} comes within {cut['_distance']} of the defender."
    return f"{short_name(cut,0)} finds {short_name(cut,1)} {cut['_distance']} from the rim."


def game_frame(t, clips):
    number=next(i for i,row in enumerate(CUTS) if row[1]<=t<row[4])
    clip=clips[number]
    _,start,forecast,reveal,end,*_=CUTS[number]
    if t<forecast:
        phase=0
        progress=(t-start)/(forecast-start)
        board_t=clip["historyTime"]*(1-progress)
    elif t<reveal:
        phase=1
        progress=(t-forecast)/(reveal-forecast)
        board_t=0
    else:
        phase=2
        progress=(t-reveal)/(end-reveal)
        board_t=min(1,progress/.76)*(clip["event"]["time"]+.88)
    screen=base_court().copy()
    d=ImageDraw.Draw(screen)
    heading(d,f"HELD-OUT REPLAY  /  {number+1:02d}")
    frame=nearest(clip["frames"],clip["_times"],board_t)
    trace(d,clip,frame,phase,t)
    if phase==0:
        pill(d,134,238,"RECORDED MOVEMENT")
    elif phase==1:
        pill(d,134,238,"FORECAST LOCKED",True)
    else:
        pill(d,134,238,"TRACKING REVEAL",True)
    time_text=f"T {board_t:+.2f}s"
    word(d,946,252,time_text,25,DIN,SUN if phase==1 else SOFT,align="right",spacing=1.2)
    if number==0 and phase==0:
        word(d,54,139,"CAN YOU CALL THE NEXT ACTION?",76,DIN,max_width=972)
        word(d,55,1087,"THE MODEL GETS HALF A SECOND OF TRACKING",33,DIN,SUN,spacing=1.1,max_width=970)
        word(d,55,1144,"Pick the next action before the court freezes.",30,SANS,SOFT)
    elif phase==0:
        word(d,54,145,"WATCH THE BALL HANDLER",72,DIN,max_width=972)
        word(d,55,1092,"YOUR CALL",26,DIN,SUN,spacing=2)
        word(d,53,1135,"WHAT HAPPENS NEXT?",80,DIN,max_width=972)
    elif phase==1:
        word(d,54,143,"THE MODEL'S CALL",72,DIN)
        word(d,54,1082,"NEXT 1.5 SECONDS",25,DIN,SUN,spacing=2)
        text=NAMES[clip["prediction"]]
        word(d,52,1125,text,100,DIN,TEXT)
        if clip["prediction"]=="other":
            word(d,308,1162,"No named action called",29,SANS,SOFT)
    else:
        label_seen=clip["event"]["time"]<=board_t+.03
        word(d,54,144,"HERE'S WHAT MOVED" if label_seen else "ROLL THE TRACKING",72,DIN,max_width=970)
        tag="POSSIBLE SCREEN" if clip["truth"]=="screen" else "KICK-OUT TRACKED"
        word(d,54,1080,"MODEL  /  "+NAMES[clip["prediction"]],27,DIN,DIM,spacing=1.2)
        if label_seen:
            word(d,1026,1080,f"LABELED  /  +{clip['event']['time']:.2f}s",27,DIN,SUN,align="right",spacing=1.2)
            word(d,52,1116,tag,74,DIN,TEXT if clip["correct"] else SUN,max_width=966)
            word(d,55,1200,legend(clip["event"],clip),29,SANS,SOFT,max_width=970)
        else:
            word(d,52,1130,"TRACKING CONTINUES",73,DIN,max_width=970)
    ticks(d,phase,progress)
    rule(d,0,1344,W,EDGE,10)
    rule(d,0,1344,W*(t+1/FPS)/SECONDS,SUN,10)
    return screen


def closing(t,metrics):
    im=Image.new("RGB",(W,H),BG)
    d=ImageDraw.Draw(im)
    logo(d,55,104,large=True)
    rule(d,54,195,1026)
    word(d,53,392,"WHAT DID YOU",106,DIN,max_width=970)
    word(d,50,498,"SEE COMING?",150,DIN,SUN,max_width=977)
    count=metrics["aggregate"]["samples"]
    games=len(metrics["games"])
    word(d,54,748,f"{count:,} TEST WINDOWS   /   {games} HELD-OUT GAMES",34,DIN,SOFT,spacing=1.3,max_width=966)
    word(d,54,806,f"Named-action macro F1: {metrics['aggregate']['namedMacroF1']:.3f}",31,SANS,SOFT)
    word(d,54,863,"Tactical labels were estimated from recorded movement.",28,SANS,DIM,max_width=970)
    rule(d,0,1344,W,EDGE,10)
    rule(d,0,1344,W*(t+1/FPS)/SECONDS,SUN,10)
    return im


def load_inputs(replays, metrics):
    raw=json.loads(replays.read_text())
    m=json.loads(metrics.read_text())
    if raw.get("exampleOnly") or raw["horizonSeconds"]!=1.5:
        raise ValueError("Expected 1.5-second held-out tracking replays.")
    holdout=m["holdout"]
    if raw["labels"]!=m["labels"]:
        raise ValueError("Replay and metric labels differ.")
    lookup={c["id"]:c for c in raw["clips"]}
    selected=[]
    for ident,_,_,_,_,predict,truth,distance in CUTS:
        c=lookup[ident]
        if c["gameId"] not in holdout["games"] or c["prediction"]!=predict or c["truth"]!=truth:
            raise ValueError(f"Unexpected provenance or label for {ident}")
        c["_times"]=[f["t"] for f in c["frames"]]
        c["_indexes"]={p["id"]:i for i,p in enumerate(c["players"])}
        c["_distance"]=distance
        if distance not in c["event"]["evidence"]:
            raise ValueError(f"Distance changed in {ident}. Review the caption.")
        f=nearest(c["frames"],c["_times"],0)
        c["_flip"]=np.median([p[0] for p in f["players"] if p is not None])>47
        selected.append(c)
    return selected,holdout


def main():
    cv2.setNumThreads(2)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replays",type=Path,required=True)
    parser.add_argument("--metrics",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--samples",type=Path)
    parser.add_argument("--ffmpeg")
    parser.add_argument("--silent",action="store_true")
    args=parser.parse_args()
    clips,metrics=load_inputs(args.replays,args.metrics)
    render=lambda t:game_frame(t,clips) if t<22 else closing(t,metrics)
    if args.samples:
        args.samples.mkdir(parents=True,exist_ok=True)
        for t in (.4,2.72,6.65,8.33,9.6,13.8,15.2,16.4,21.4,23):
            im=render(t)
            im.thumbnail((324,405))
            im.save(args.samples/f"t-{t:.2f}.jpg",quality=93)
        return
    ffmpeg=ffmpeg_path(args.ffmpeg)
    if not ffmpeg and not args.silent:
        raise SystemExit("Install FFmpeg with libx264 and AAC, or pass --silent.")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="read-playbook-") as tmp:
        silent=args.output if args.silent else Path(tmp)/"silent.mp4"
        out=video_writer(silent,W,H,FPS,ffmpeg)
        try:
            for i in range(FPS*SECONDS):
                out.write(cv2.cvtColor(np.asarray(render(i/FPS)),cv2.COLOR_RGB2BGR))
                if not i % 150:
                    print(f"{i}/{FPS*SECONDS} frames",flush=True)
        finally:
            out.release()
        if not args.silent:
            score=Path(tmp)/"score.wav"
            make_score(score,"playbook")
            mux_score(ffmpeg,silent,score,args.output,SECONDS)


if __name__=="__main__":
    main()
