#!/usr/bin/env python3
"""An original, quiet electronic score with accents on editorial cuts."""
from pathlib import Path
import argparse
import wave

import numpy as np

RATE=48000


def make_score(path, edition):
    if edition=="broadcast":
        duration,final=36,33
        quarters=[0,2.75,6.35,12.2,15.,18.2,23.,25.45,28.15,33.]
        pauses=[(2.75,6.35),(15.,18.2),(25.45,28.15)]
    elif edition=="playbook":
        duration,final=25,22
        quarters=[0,2.35,4.1,7.65,9.25,10.75,14.5,16.1,17.7,22.]
        pauses=[(2.35,4.1),(9.25,10.75),(16.1,17.7)]
    else:
        raise ValueError(edition)
    beat=60/105
    MIX=np.zeros((RATE*duration,2))
    RNG=np.random.default_rng(10)

    def time(duration):
        return np.arange(round(duration*RATE))/RATE


    def add(start, signal, level, pan=0):
        i=round(start*RATE)
        s=signal[:len(MIX)-i]
        theta=(pan+1)*np.pi/4
        MIX[i:i+len(s)] += s[:,None]*level*np.array([np.cos(theta),np.sin(theta)])


    def kick(start, level):
        t=time(.31)
        x=np.sin(2*np.pi*(48*t+48*(1-np.exp(-t*25))/25))
        add(start,x*np.exp(-t*15)*np.minimum(1,t*500),level)


    def hat(start, level, pan):
        t=time(.085)
        x=RNG.standard_normal(len(t))
        add(start,(x-np.roll(x,1))*.40*np.exp(-t*47)*np.minimum(1,t*1500),level,pan)


    def clap(start,level):
        t=time(.17)
        x=RNG.standard_normal(len(t))
        shape=sum(np.exp(-np.maximum(0,t-i)*43)*(t>=i) for i in [0,.014,.029])
        add(start,(x-.73*np.roll(x,1))*shape*np.minimum(1,t*1600)*.23,level,-.16)


    def bass(start, hz, level, length=.39):
        t=time(length)
        x=np.sin(2*np.pi*hz*t) + .25*np.sin(4*np.pi*hz*t)
        env=np.minimum(1,t*55)*np.exp(-t*6)*np.minimum(1,(length-t)*22)
        add(start,x*env,level)


    def click(start,hz=430,level=.18,pan=.18):
        t=time(.14)
        x=np.sin(2*np.pi*hz*t)+.33*np.sin(2*np.pi*hz*1.51*t)
        add(start,x*np.exp(-t*27)*np.minimum(1,t*360),level,pan)


    def swell(start, length=.37, tone=160):
        t=time(length)
        u=t/length
        x=.45*np.sin(2*np.pi*(tone*t+95*t*t)) + .17*RNG.standard_normal(len(t))
        add(start,x*np.sin(np.pi*u)**2,.14,.21)

    for b in range(int(duration/beat)):
        start=.04+b*beat
        if start>duration-1.8:
            break
        paused=any(a<=start<b for a,b in pauses)
        if not paused and b%4 in (0,2,3):
            kick(start,.46 if b%4==0 else .31)
            bass(start,[49,43.65,55,46.25][(b//8)%4],.24 if b%4==0 else .18)
        elif paused and b%2==0:
            click(start,230,.037,-.12)
        if b%2==1 and not paused:
            clap(start,.19)
        if not paused:
            hat(start+beat*.5,.095,.51 if b%2 else -.51)
    for i,start in enumerate(quarters):
        if i:
            swell(start-.29)
        kick(start,.72 if i in (0,3,6,9) else .42)
        click(start,(380,490,540)[i%3],.19 if i in (0,3,6,9) else .14)
        if i in (1,4,7):
            click(start+.09,685,.09,-.34)
        if i in (2,5,8,9):
            bass(start,47,.24,length=.58)
    t=time(duration-final)
    chord=sum(np.sin(2*np.pi*f*t)/(k+2) for k,f in enumerate((73.42,110,146.84,174.61,220)))
    add(final,chord*np.minimum(1,t*6)*np.exp(-1.05*t),.14)
    MIX *= np.minimum(1,np.arange(len(MIX))/750)[:,None]
    MIX *= np.minimum(1,(len(MIX)-np.arange(len(MIX)))/RATE)[:,None]
    peak=np.max(np.abs(MIX))
    pcm=np.int16(np.clip(MIX*(.85/peak),-.85,.85)*32767)
    with wave.open(str(path),"wb") as out:
        out.setnchannels(2)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes(pcm.tobytes())

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("edition",choices=["broadcast","playbook"])
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    make_score(args.output,args.edition)
