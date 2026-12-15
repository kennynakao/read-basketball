#!/usr/bin/env python3
"""Build one portable, self-contained demo. Optional video stays local."""
from pathlib import Path
import argparse, base64, json, gzip, math

BASE=Path(__file__).resolve().parents[1]
def read(path):
    return json.loads(path.read_text())
V2_FILES = {
    'report': 'v2.json',
    'position': 'v2-position.json',
    'motion': 'v2-motion.json',
    'features': 'v2-features.json',
}
ACTIONS = ['other', 'pass', 'drive', 'screen', 'shot']


def load_v2(root, clips):
    paths = {key: root / name for key, name in V2_FILES.items()}
    if not any(path.exists() for path in paths.values()):
        return None
    missing = [path.name for path in paths.values() if not path.is_file()]
    if missing:
        raise ValueError('Incomplete v2 bundle. Supply: ' + ', '.join(missing))
    result = {key: read(path) for key, path in paths.items()}

    def validate_model(name, width):
        model = result[name]
        if model.get('labels', ACTIONS) != ACTIONS or len(model.get('mean', [])) != width \
                or len(model.get('spread', [])) != width or not model.get('layers'):
            raise ValueError(f'Invalid READ v2 {name} model. Expected {width} features and five action scores.')
        model.setdefault('labels', ACTIONS)

    validate_model('position', 93)
    validate_model('motion', 150)
    for section in ('historical', 'fresh'):
        reports = result['report'].get(section, {})
        if not all(key in reports for key in ('motion','position','old','baseline')):
            raise ValueError(f'Missing READ v2 benchmark reports in {section}.')
    vectors = result['features']
    invalid = []
    for clip in clips:
        row = vectors.get(clip['id'])
        if not isinstance(row, list) or len(row) != 150 or not all(
            type(value) in (int, float) and math.isfinite(value) for value in row
        ):
            invalid.append(clip['id'])
    if invalid:
        raise ValueError('Expected 150 finite prefix features for replay clips: ' + ', '.join(invalid))
    result['features'] = {c['id']: vectors[c['id']] for c in clips}
    return result


def bundle(v2_dir=None):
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
    extra=read(BASE/'examples/film/landscape.json')
    for c in extra:
        data['film'].append(read(BASE/'examples/film'/c['file']))
    v2 = load_v2(v2_dir or pub, data['model']['clips'])
    if v2 is not None:
        data['v2'] = v2
        alerts=(v2_dir or pub) / 'v2-alerts.json'
        if alerts.is_file(): v2['alerts']=read(alerts)
        if (pub/'hybrid.json').exists():
            v2['report']=read(pub/'hybrid.json')
            v2['early']=read(pub/'early-settings.json')
            import hashlib
            if hashlib.sha256((pub/'hybrid-motion.json').read_bytes()).hexdigest()!=v2['early']['weightsSHA256']:
                raise ValueError('Early settings and motion weights disagree')
            v2['report'].update(read(pub/'early.json'))
            v2['alerts']=read(pub/'hybrid-alerts.json')
            for mode in ('motion','position'):
                v2[mode]=read(pub/('hybrid-'+mode+'.json'))
        else: raise ValueError('Missing the frozen hybrid evaluation and trained models.')
    return data
def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,default=BASE/'index.html')
    cli.add_argument('--video',type=Path)
    cli.add_argument('--v2-dir',type=Path,help='Optional path to the four v2 input reports')
    args=cli.parse_args()
    web=BASE/'web'
    source=(web/'template.html').read_text()
    data=json.dumps(bundle(args.v2_dir),separators=(',',':'),allow_nan=False).encode()
    def b64(b):return base64.b64encode(b).decode('ascii')
    for k,v in [('STYLE',(web/'main.css').read_text()),('ENGINE',(web/'predict.js').read_text()+'\n'+(web/'court.js').read_text()),('APP',(web/'app.js').read_text()),('DATA',b64(gzip.compress(data,compresslevel=8,mtime=0))),('VIDEO',('data:video/mp4;base64,'+b64(args.video.read_bytes())) if args.video else 'READ-Azure.mp4')]:
        source=source.replace('@@'+k+'@@',v)
    args.out.write_text(source)
    print(args.out.name,len(source))
if __name__=='__main__':main()
