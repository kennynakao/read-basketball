#!/usr/bin/env python3
"""Render the READ portrait demo using local broadcast cuts and exported predictions."""
import argparse
import json
import math
import tempfile
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common import BOLD, DIN, SANS, ffmpeg_path, mux_score, video_writer
from score import make_score

W, H, FPS, SECONDS = 1080, 1350, 30, 36
INK, PANEL, PANEL2, EDGE = "#101114", "#191b20", "#22252b", "#34373c"
WHITE, SOFT, QUIET, YELLOW = "#f7f8fb", "#cdd0d7", "#969da8", "#f9ed57"
FILM = [
    dict(key="ha", teams=("CLE", "BKN"), subject="JARRETT ALLEN", outcome="ALLEN SCORES",
         lower="Harden finds Allen inside.", cut=90, rim=131, last=141, range=142),
    dict(key="second", teams=("IND", "CLE"), subject="LEBRON JAMES", outcome="JAMES WINS IT",
         lower="A three at the buzzer. Cleveland wins.", cut=120, rim=289, last=350, range=355),
]
cv2.setNumThreads(2)


def read_json(path):
    return json.loads(path.read_text())


@lru_cache(maxsize=40)
def font(size, face):
    return ImageFont.truetype(face, size)


def line(d, x, y, message, size=25, fill=WHITE, face=BOLD, track=0, align="left"):
    f = font(size, face)
    length = f.getlength(message) + track * max(0, len(message) - 1)
    if align == "right":
        x -= length
    if not track:
        d.text((x, y), message, fill=fill, font=f, anchor="lt")
        return
    for letter in message:
        d.text((x, y), letter, fill=fill, font=f, anchor="lt")
        x += f.getlength(letter) + track


def fit(d, x, y, message, size=30, width=966, **kw):
    face = kw.get("face", BOLD)
    while font(size, face).getlength(message) > width:
        size -= 1
    line(d, x, y, message, size, **kw)


def logo(d, x=55, y=65, large=False):
    f = 2.1 if large else 1.0
    for off in [0, 12]:
        d.polygon([(x+off*f,y+26*f),(x+(off+13)*f,y),(x+(off+21)*f,y),(x+(off+8)*f,y+26*f)],fill=YELLOW)
    line(d, x+45*f, y-1*f, "READ", int(34*f), WHITE, DIN, 2)


def ticks(d, active, local, sl, x=54, y=1220):
    labels = ["01  WATCH", "02  FORECAST", "03  REVEAL"]
    width = 310
    for j,lbl in enumerate(labels):
        off = x+332*j
        d.rectangle((off,y,off+width,y+3),fill=EDGE)
        if j < active:
            d.rectangle((off,y,off+width,y+3),fill=QUIET)
        if j == active:
            d.rectangle((off,y,off+max(4,round(width*local/sl)),y+3),fill=YELLOW)
        line(d,off,y+18,lbl,22,YELLOW if j==active else QUIET,DIN,1.8)


def overlay_mask(rgb, geom, frame, target):
    mark = geom["masks"].get(target,{})
    nearest = next((str(frame+off) for off in (0,-1,1,-2,2,-3,3) if str(frame+off) in mark),None)
    a = geom["feet"][frame].get(target)
    if a is None:
        return rgb
    sx = rgb.shape[1]/geom["width"]
    sy = rgb.shape[0]/geom["height"]
    p = (int(a[0]*sx),int(a[1]*sy))
    result=rgb.copy()
    if nearest:
        points=mark[nearest][2]
        polys=[np.rint(np.array(poly).reshape(-1,2)*[sx,sy]).astype('int32') for poly in points if len(poly)>=6]
        if polys:
            mask=np.zeros(rgb.shape[:2],np.uint8)
            cv2.fillPoly(mask,polys,255)
            pixels=mask>0
            result[pixels] = np.round(result[pixels]*.58 + np.array([249,237,87])*.42).astype('uint8')
            cv2.polylines(result,polys,True,(249,237,87),3,cv2.LINE_AA)
    cv2.ellipse(result,p,(22,7),0,0,360,(249,237,87),2,cv2.LINE_AA)
    return result


class Footage:
    def __init__(self, film, geometry):
        self.geometry = read_json(geometry)
        self.captures = {}
        self.positions = {}
        for item in FILM:
            key=item["key"]
            cap=cv2.VideoCapture(str(film/f"{key}.mp4"))
            if not cap.isOpened():
                raise ValueError(f"Missing original {key} source")
            self.captures[key]=cap
            self.positions[key]=0

    @lru_cache(maxsize=20)
    def get(self,key,f,highlight):
        cap=self.captures[key]
        n=self.positions[key]
        if f<n:
            cap.set(cv2.CAP_PROP_POS_FRAMES,f)
            n=f
        while n<f:
            if not cap.grab():
                raise ValueError(f"Short original {key} source")
            n+=1
        ok,frame=cap.read()
        if not ok:
            raise ValueError(f"Could not decode {key} frame {f}")
        self.positions[key]=n+1
        frame=cv2.resize(frame,(W,608),interpolation=cv2.INTER_AREA)
        array=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        if highlight:
            array=overlay_mask(array,self.geometry[key],f,"A")
        return Image.fromarray(array)


def badge(d, x, y, words, accent=False):
    width=font(23,DIN).getlength(words)+36
    d.rounded_rectangle((x,y,x+width,y+42),radius=4,fill=YELLOW if accent else INK,outline=None if accent else EDGE,width=1)
    line(d,x+18,y+12,words,23,INK if accent else WHITE,DIN)
    return width


def header(d,title):
    logo(d)
    line(d,1026,68,title,26,QUIET,DIN,2.3,"right")
    d.line((54,113,1026,113), fill=EDGE,width=2)


def title(d,kicker,h1,h2,caption):
    line(d,53,838,kicker,26,YELLOW,DIN,2.3)
    fit(d,51,879,h1,116,face=DIN)
    if h2:
        fit(d,51,983,h2,116,face=DIN)
    if caption:
        fit(d,54,1120 if h2 else 1020,caption,30,face=SANS,fill=SOFT)


def event_name(raw):
    if isinstance(raw,dict):
        raw=raw.get("label",raw.get("class",raw.get("type","")))
    if raw is None:
        return ""
    s=str(raw).replace("_"," ").replace("-"," ").lower()
    options = {
        "shot":"SHOT", "pass":"PASS", "drive":"DRIVE",
        "hold":"HOLD / RESET", "none":"NO IMMEDIATE EVENT",
        "off ball cut":"OFF-BALL CUT", "cut":"OFF-BALL CUT",
        "screen":"SCREEN", "no event":"NO IMMEDIATE EVENT",
        "reset":"HOLD / RESET", "other":"OTHER",
    }
    return options.get(s,s.upper())


def film_scene(t,footage,predictions):
    idx=0 if t<12.2 else 1
    key=FILM[idx]["key"]
    m=FILM[idx]
    local=t-(12.2 if idx else 0.)
    hold=2.75 if idx==0 else 2.8
    play=6.35 if idx==0 else 6.0
    end=12.2 if idx==0 else 10.8
    call=predictions.get(key,{})
    cut=int(call.get("cutoffFrame",m['cut']))
    pred=event_name(call.get("prediction"))
    horizon=call.get("horizonSeconds",1.5)
    if not 0<=cut<m["rim"]:
        raise ValueError(f"{key}: unusable cutoff frame {cut}")
    if local<hold:
        fr=round(cut*local/hold)
        stage=0
    elif local<play:
        fr=cut
        stage=1
    else:
        u=(local-play)/(end-play)
        fr=round(cut+(m["last"]-cut)*min(1,u/0.88))
        stage=2
    im=Image.new('RGB',(W,H),INK)
    d=ImageDraw.Draw(im)
    header(d,f"{m['teams'][0]}  /  {m['teams'][1]}    •    GAME FILM")
    im.paste(footage.get(key,fr,stage==1),(0,172))
    d=ImageDraw.Draw(im)
    d.rectangle((0,171,1080,173),fill=EDGE)
    d.rectangle((0,778,1080,780),fill=EDGE)
    badge(d,54,194,["GAME FILM","PAUSED","ACTUAL PLAY"][stage],stage==1)
    if stage==0:
        if idx==0:
            title(d,"READ  /  BASKETBALL MOVEMENT FORECASTING","CAN YOU READ THE PLAY","BEFORE IT HAPPENS?","Pick the next move before the reveal.")
        else:
            title(d,"CLEVELAND  /  FINAL POSSESSION","THREE SECONDS LEFT.","WHAT'S THE NEXT MOVE?","Watch James after the catch.")
        ticks(d,0,local,hold)
    elif stage==1:
        if pred and local>=hold+1.15:
            title(d,"MODEL FORECAST  /  BEFORE THE RELEASE",pred,"IN THE NEXT "+f"{float(horizon):g} SECONDS","The model only saw the play up to the freeze.")
        else:
            title(d,"YOUR READ  /  BEFORE THE RELEASE","WHAT HAPPENS","NEXT?","The yellow outline marks the ball handler.")
        line(d,54,1290,"BROADCAST DEMO  /  HAND-MARKED COURT POSITIONS",23,QUIET,DIN,1.3)
        ticks(d,1,local-hold,play-hold)
    else:
        if fr>=m["rim"]:
            title(d,"ACTUAL OUTCOME",m["outcome"],"",m["lower"])
            if pred:
                line(d,54,1104,"MODEL CALLED "+pred,27,YELLOW,DIN,1.3)
        else:
            title(d,"ACTUAL OUTCOME","BACK TO THE PLAY","",f"Follow {m['subject'].replace('LEBRON','LeBron').title().replace('Lebron','LeBron')} as the play continues.")
        ticks(d,2,local-play,end-play)
    return im


def target_point(p, orient):
    x,y=p[:2]
    return (538+(25-y)*15.5 if orient==0 else 538+(y-25)*15.5,
            273+(x if orient==0 else 94-x)*15.5)


def court(d):
    def p(x,y): return (538+(y-25)*15.5,273+x*15.5)
    border="#50535a"
    d.rectangle((p(0,0),p(47,50)),fill=PANEL,outline=border,width=3)
    d.rectangle((p(0,17),p(19,33)),fill=PANEL2,outline=border,width=3)
    d.line((p(4,22),p(4,28)),fill=QUIET,width=4)
    x,y=p(5.25,25);d.ellipse((x-11,y-11,x+11,y+11),outline=SOFT,width=2)
    for a,b in [(5.25,4),(19,6),(47,6)]:
        x,y=p(a,25);r=b*15.5
        d.arc((x-r,y-r,x+r,y+r),0 if a!=47 else 180,180 if a!=47 else 360,fill=border,width=3)
    r=23.75*15.5;x,y=p(5.25,25)
    q=math.degrees(math.acos(22/23.75))
    d.arc((x-r,y-r,x+r,y+r),q,180-q,fill=border,width=3)
    far=5.25+math.sqrt(23.75**2-22**2)
    for a in (3,47):
        d.line((p(0,a),p(far,a)),fill=border,width=3)


def label_for(value, candidates):
    if isinstance(value,int) and 0<=value<len(candidates):
        return event_name(candidates[value])
    return event_name(value)


def clipped(p):
    return max(76,min(1004,p[0])),max(270,min(1005,p[1]))


def court_scene(t, replay):
    now=t-23
    start=-min(1.60,abs(replay["frames"][0]["t"]))
    horizon=float(replay.get("horizonSeconds",1.5))
    if now<2.45:
        local=start*(1-now/2.45)
        stage=0
    elif now<5.15:
        local=0
        stage=1
    else:
        event_t=replay.get("event",{}).get("time")
        end=max(horizon+.36,(event_t or 0)+.36)
        local=end*min((now-5.15)/3.15,1)
        stage=2
    fs=replay["frames"]
    fr=min(fs,key=lambda f:abs(f["t"]-local))
    atcut=min(fs,key=lambda f:abs(f["t"]))
    orient=int(np.median([p[0] for p in atcut["players"] if p[0] is not None])>47)
    im=Image.new("RGB",(W,H),INK)
    d=ImageDraw.Draw(im)
    header(d,"HELD-OUT NBA TRACKING")
    team_names=sorted({p["team"] for p in replay["players"]})
    game=replay.get("matchup") or "  /  ".join(team_names)+"    •    SPORTVU"
    line(d,55,153,game.upper(),28,WHITE,DIN,2)
    clock=fr.get("clock")
    if isinstance(clock,(int,float)):
        clock=f"{int(clock)//60:02d}:{int(clock)%60:02d}"
    line(d,1025,154,f"Q{replay.get('quarter','?')}   •   {clock or 'REPLAY'}",26,QUIET,DIN,2,"right")
    court(d)
    line(d,903,220,f"{fr['t']:+.2f}s",24,YELLOW if stage==1 else QUIET,DIN,1.4,"right")
    players=replay["players"]
    order=[]
    handler=fr.get("handler")
    team=fr.get("offense") or atcut.get("offense")
    for i,a in enumerate(players):
        if team is None: offense=i<5
        else: offense=str(a.get("team"))==str(team)
        order.append((i,a,offense,str(a.get("id"))==str(handler)))
    for i,a,offense,is_handler in sorted(order,key=lambda v:v[-1]):
        p=fr["players"][i]
        if p is None or p[0] is None or (p[0] if orient==0 else 94-p[0])>47:
            continue
        xy=clipped(target_point(p,orient))
        tail=[]
        for sample in fs:
            if fr["t"]-.42<=sample["t"]<=fr["t"]:
                samplep=sample["players"][i]
                if samplep is not None and samplep[0] is not None:
                    tail.append(clipped(target_point(samplep,orient)))
        if len(tail)>1:
            d.line(tail,fill=YELLOW if is_handler else "#60646d" if offense else "#43464d",width=4)
        if offense or is_handler:
            r=16
            d.ellipse((xy[0]-r,xy[1]-r,xy[0]+r,xy[1]+r),fill=YELLOW if is_handler else WHITE,outline=INK,width=2)
        else:
            r=10
            for j in (-1,1):
                d.line(((xy[0]-r,xy[1]-j*r),(xy[0]+r,xy[1]+j*r)), fill=QUIET, width=4)
    ball=fr.get("ball")
    if ball is not None and ball[0] is not None:
        x,y=clipped(target_point(ball,orient))
        if stage==2:
            trail=[clipped(target_point(frame["ball"],orient)) for frame in fs
                   if max(0,fr["t"]-.45)<=frame["t"]<=fr["t"] and frame.get("ball") and frame["ball"][0] is not None]
            if len(trail)>1:
                d.line(trail,fill=YELLOW,width=3)
        d.ellipse((x-7,y-7,x+7,y+7),fill=YELLOW,outline=INK,width=2)
    pred=label_for(replay.get("prediction"),replay["_labels"])
    truth=label_for(replay.get("truth"),replay["_labels"])
    if stage==0:
        badge(d,169,208,"TRACKING PREFIX")
        line(d,53,1044,"A GAME THE MODEL DIDN’T TRAIN ON",52,face=DIN)
        line(d,54,1121,"The model sees the tracking only up to the freeze.",29,SOFT,SANS)
        ticks(d,0,now,2.45)
    elif stage==1:
        badge(d,169,208,"FORECAST LOCKED",True)
        line(d,53,1043,f"MODEL CALL  /  NEXT {horizon:g} SECONDS",28,YELLOW,DIN,2)
        fit(d,53,1091,pred,92,face=DIN)
        ticks(d,1,now-2.45,2.7)
    else:
        badge(d,169,208,"WHAT ACTUALLY HAPPENED",True)
        line(d,53,1043,"THE MODEL PICKED",24,QUIET,DIN,1.8)
        line(d,576,1043,"TRACKING LABEL",24,YELLOW,DIN,1.8)
        fit(d,53,1088,pred,61,width=470,face=DIN,fill=SOFT)
        fit(d,576,1088,truth,61,width=448,face=DIN)
        ticks(d,2,now-5.15,4.85)
    return im


def end_scene(t):
    im=Image.new("RGB",(W,H),INK)
    d=ImageDraw.Draw(im)
    logo(d,54,135,large=True)
    d.line((53,258,1026,258),fill=EDGE,width=2)
    line(d,54,445,"YOU'RE ON THE FLOOR.",94,WHITE,DIN)
    line(d,54,540,"WHAT'S YOUR READ?",108,YELLOW,DIN)
    line(d,54,767,"Basketball movement forecasting",34,SOFT,SANS)
    line(d,54,1184,"GAME FILM  /  NBA   ·   TRACKING  /  SPORTVU",25,QUIET,DIN,1.5)
    return im


def prepare_replay(path):
    if not path.exists():
        return None
    raw=read_json(path)
    if raw.get("exampleOnly"):
        raise ValueError("Refusing to render example-only coordinates")
    clips=raw["clips"]
    for clip in clips:
        clip["_labels"]=raw["labels"]
        clip["horizonSeconds"]=raw.get("horizonSeconds",1.5)
    if not clips:
        return None
    def score(clip):
        truth=label_for(clip.get("truth"),clip["_labels"])
        pred=label_for(clip.get("prediction"),clip["_labels"])
        # Prefer a concrete event, with the behavior of the ball obvious from the replay.
        return ((truth in ("SHOT","PASS"))*2 + (pred in ("SHOT","PASS")),
                min(1.5, float(clip["frames"][-1]["t"])))
    misses=[c for c in clips if c.get("truth") != c.get("prediction")]
    return max(misses or clips, key=score)


def render(t,footage,predictions,replay):
    if t<23:
        im=film_scene(t,footage,predictions)
    elif t<33 and replay is not None:
        im=court_scene(t,replay)
    elif t<33:
        # A preview placeholder is kept out of the deliverable when the real replay is ready.
        im=Image.new("RGB",(W,H),INK)
        d=ImageDraw.Draw(im)
        header(d,"PENDING HELD-OUT DATA")
        line(d,53,630,"REPLAY SLOT",105,WHITE,DIN)
    else:
        im=end_scene(t)
    d=ImageDraw.Draw(im)
    d.rectangle((0,1341,W,H),fill=EDGE)
    d.rectangle((0,1341,round(W*(t+1/FPS)/SECONDS),H),fill=YELLOW)
    return im


def load_film_predictions(path):
    if not (path/"manifest.json").exists():
        return {}
    predictions={}
    for row in read_json(path/"manifest.json"):
        if row["leadsTo"]!="shot":
            continue
        file=path/(row["id"]+".prediction.json")
        if not file.exists():
            continue
        prediction=read_json(file)
        if abs(float(prediction["inputEndTime"]))>1e-5:
            raise ValueError(f"{row['id']} has an input after its forecast cutoff")
        predictions[row["shotClip"]]=dict(prediction,cutoffFrame=row["cutoffFrame"])
    return predictions

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--film",type=Path,required=True,help="directory containing authorized ha.mp4 and second.mp4")
    parser.add_argument("--geometry",type=Path,required=True,help="display silhouettes and tracking markers")
    parser.add_argument("--film-predictions",type=Path,required=True)
    parser.add_argument("--replays",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--samples",type=Path,help="write review stills here instead of video")
    parser.add_argument("--ffmpeg")
    parser.add_argument("--silent",action="store_true")
    args=parser.parse_args()
    footage=Footage(args.film,args.geometry)
    predictions=load_film_predictions(args.film_predictions)
    replay=prepare_replay(args.replays)
    if replay is None or set(predictions)!={"ha","second"}:
        raise SystemExit("Both real film predictions and a held-out replay are required.")
    if args.samples:
        args.samples.mkdir(parents=True,exist_ok=True)
        for t in (0.25,4.55,11.8,14.2,17,22,24.5,27.5,30.5,34):
            im=render(t,footage,predictions,replay)
            im.thumbnail((360,450))
            im.save(args.samples/f"sample-{t:g}.jpg",quality=90)
        return
    ffmpeg=ffmpeg_path(args.ffmpeg)
    if not ffmpeg and not args.silent:
        raise SystemExit("Install FFmpeg with libx264 and AAC, or pass --silent.")
    print("Film labels:",{k:v["prediction"] for k,v in predictions.items()},
          "held-out:",replay["id"],replay["truth"],replay["prediction"],flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="read-broadcast-") as tmp:
        silent=args.output if args.silent else Path(tmp)/"silent.mp4"
        out=video_writer(silent,W,H,FPS,ffmpeg)
        try:
            for i in range(FPS*SECONDS):
                rgb=np.asarray(render(i/FPS,footage,predictions,replay))
                out.write(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
                if not i % 180:
                    print(f"{i}/{FPS*SECONDS} frames",flush=True)
        finally:
            out.release()
        if not args.silent:
            score=Path(tmp)/"score.wav"
            make_score(score,"broadcast")
            mux_score(ffmpeg,silent,score,args.output,SECONDS)


if __name__=="__main__":
    main()
