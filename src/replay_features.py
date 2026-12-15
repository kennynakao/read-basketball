"""Derive frozen replay features from original full-rate SportVU tracking."""
import argparse, json
from pathlib import Path
import numpy as np
from forecast_tracking import load
from predict_motion import features_at_cutoff
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('data', type=Path,help='Directory of raw game JSONs or NPZ files')
    parser.add_argument('--clips', type=Path,default=Path('examples/model/replays.json'))
    parser.add_argument('--out',type=Path,default=Path('reports/v2-features.json'))
    args=parser.parse_args()
    clips=json.loads(args.clips.read_text())['clips']
    result={}
    for game in sorted({c['gameId'] for c in clips}):
        g=load(args.data/(game+'.json'),args.data/(game+'.npz'))
        for c in clips:
            if c['gameId']!=game: continue
            i=int(c['id'].split('-')[-1])
            assert abs(g.time[i]-c['archiveTime'])<.001
            assert abs(float(g.clock[i])-c['clock'])<.01 and g.quarter[i]==c['quarter']
            result[c['id']]=features_at_cutoff(g,g.time[i]).tolist()
    assert len(result)==len(clips)
    args.out.write_text(json.dumps(result,separators=(',',':'),allow_nan=False))
    print(len(result),'clip histories encoded',args.out)
if __name__=='__main__': main()
