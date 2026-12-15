#!/usr/bin/env python3
"""Build one portable, self-contained demo. Optional video stays local."""
from pathlib import Path
import argparse, base64, json, gzip

BASE=Path(__file__).resolve().parents[1]
def read(path):
    return json.loads(path.read_text())
def bundle():
    data={}
    for key in ['patterns','model']:
        root=BASE/'examples'/key
        clips=read(root/'replays.json')['clips']
        pairs=read(root/'replay-exact-frames.json') if key=='model' else {}
        for c in clips:
            c['kind']=key
            if c['id'] in pairs: c['pair']=pairs[c['id']]
            f0=next(f for f in c['frames'] if f['t']==0)
            for f in c['frames']:
                if (f['t']!=0 and f['t']!=c.get('historyTime')):
                    f['players']=[[round(x,3),round(y,3)] for x,y in f['players']]
                if f['ball']: f['ball']=[round(n,3) for n in f['ball']]
                if f['t']!=c.get('historyTime'): f['t']=round(f['t'],4)
            c['handler']=c.get('handler',f0['handler'])
            c['offense']=c.get('offense',f0['offense'])
            c['defense']=next(p['team'] for p in c['players'] if p['team']!=c['offense'])
        data[key]={'clips':clips,'fit':read(root/'fitted.json'),'report':read(root/'metrics.json')}
    pub=BASE/'reports'
    for key in ['cloud','video','tactic']:
        if (pub/(key+'.json')).exists():data[key]=read(pub/(key+'.json'))
    if (pub/'cloud-weights.json').exists():data['cloudfit']=read(pub/'cloud-weights.json')
    if (pub/'tactic-weights.json').exists():data['tacticfit']=read(pub/'tactic-weights.json')
    if (pub/'tactic-replays.json').exists():
        data['tacticClips']=read(pub/'tactic-replays.json')['clips']
        for c in data['tacticClips']:
            c['kind']='tactic'
            for f in c['frames']:
                if f['t']!=0 and f['t']!=c['historyTime']:
                    f['players']=[[round(x,3),round(y,3)] for x,y in f['players']]
                if f['ball']: f['ball']=[round(n,3) for n in f['ball']]
    data['film']=[read(BASE/'examples/film'/(x+'.input.json')) for x in ['ha-pass','ha-shot','second-pass','second-shot']]
    return data
def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,default=BASE/'index.html')
    cli.add_argument('--video',type=Path)
    args=cli.parse_args()
    web=BASE/'web'
    source=(web/'template.html').read_text()
    data=json.dumps(bundle(),separators=(',',':'),allow_nan=False).encode()
    def b64(b):return base64.b64encode(b).decode('ascii')
    for k,v in [('STYLE',(web/'main.css').read_text()),('ENGINE',(web/'predict.js').read_text()+'\n'+(web/'court.js').read_text()),('APP',(web/'app.js').read_text()),('DATA',b64(gzip.compress(data,compresslevel=8,mtime=0))),('VIDEO',('data:video/mp4;base64,'+b64(args.video.read_bytes())) if args.video else 'READ-Azure.mp4')]:
        source=source.replace('@@'+k+'@@',v)
    args.out.write_text(source)
    print(args.out.name,len(source))
if __name__=='__main__':main()
