#!/usr/bin/env python3
"""Reproduce READ v2 on the recorded games with SHA-pinned files, or use a local raw cache."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import quote

ROOT=Path(__file__).resolve().parents[1]
REPORTS=ROOT/'reports'
URL='https://raw.githubusercontent.com/linouk23/NBA-Player-Movements/master/data/2016.NBA.Raw.SportVU.Game.Logs/'
def read(name): return json.loads((REPORTS/name).read_text())
def manifest():
    older=read('cloud.json')
    history=older['trainingGames']+older['holdoutGames']
    index={}
    for row in (REPORTS/'games.txt').read_text().splitlines():
        archive,member,sha=row.split()
        index[member[:-5]]=(archive,sha)
    rows=[(game,*index[game]) for game in history]
    fresh=read('fresh-manifest.json')['selected']
    rows.extend((item['gameId'],item['archive'],item['sha']) for item in fresh)
    if len(rows)!=70 or len({r[0] for r in rows})!=70:
        raise ValueError('Expected 70 distinct games in the combined test and development lists')
    for game,archive,sha in rows:
        if not re.fullmatch(r'00215\d{5}',game) or not re.fullmatch(r'[.A-Za-z0-9]+\.7z',archive) or not re.fullmatch(r'[0-9a-f]{40}',sha):
            raise ValueError('Invalid archive record')
    rows.extend((item['gameId'],item['archive'],item['sha']) for item in read('next.json')['selected'])
    if len(rows)!=76 or len({x[0] for x in rows})!=76:raise ValueError('Expected 76 distinct games')
    rows.extend((item['gameId'],item['archive'],item['sha']) for item in read('early-games.json')['selected'])
    if len(rows)!=84 or len({x[0] for x in rows})!=84:raise ValueError('Expected 84 distinct games')
    for game,archive,sha in rows[70:]:
        if not re.fullmatch(r'00215\d{5}',game) or not re.fullmatch(r'[.A-Za-z0-9]+\.7z',archive) or not re.fullmatch(r'[0-9a-f]{40}',sha):
            raise ValueError('Invalid new evaluation record')
    return rows

def retrieve(game,archive,sha,dest):
    import requests,py7zr
    with tempfile.TemporaryDirectory(dir=dest.parent) as td:
        tmp=Path(td)
        req=requests.get(URL+quote(archive),timeout=(15,100))
        req.raise_for_status()
        b=req.content
        if hashlib.sha1(('blob '+str(len(b))+'\0').encode()+b).hexdigest()!=sha:
            raise ValueError('Archive no longer matches source manifest '+game)
        (tmp/archive).write_bytes(b)
        with py7zr.SevenZipFile(tmp/archive) as z:
            if z.getnames()!=[dest.name]: raise ValueError('Unexpected member in '+archive)
            z.extractall(path=tmp)
        raw=tmp/dest.name
        if raw.is_symlink() or not raw.is_file(): raise ValueError('Invalid game')
        os.link(raw,dest)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('runs/reproduce-v2'))
    p.add_argument('--tracking',type=Path,help='Use a directory of existing SportVU JSONs instead of downloading')
    p.add_argument('--workers',type=int,choices=[1,2,3,4],default=1)
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--evaluate-only',action='store_true',help='Use bundled frozen weights without refitting')
    args=p.parse_args()
    rows=manifest()
    if args.dry_run:
        print('44 fit, 8 validation, 12 historical, 6 January 12, 6 January 13, 8 final manifest games')
        print('First and last manifest records',rows[0],rows[-1])
        return
    out=args.out.resolve()
    if out.exists() and any(out.iterdir()): p.error('Use a new directory for each run.')
    raw=out/'data';raw.mkdir(parents=True,exist_ok=True)
    for name in ['cloud.json','cloud-weights.json','games.txt','fresh-manifest.json','next.json','early-games.json']:
        shutil.copyfile(REPORTS/name,out/name)
    def restore(records):
        for game,archive,sha in records:
            dest=raw/(game+'.json')
            if args.tracking:
                src=args.tracking.resolve()/dest.name
                if not src.is_file():raise FileNotFoundError(src)
                dest.symlink_to(src)
            else:
                retrieve(game,archive,sha,dest)
            print('Restored',game,flush=True)
    def run(name,*ids):
        subprocess.run([sys.executable,str(ROOT/'src'/name),*ids],cwd=out,
                       env={**os.environ,'WORKERS':str(args.workers)},check=True)
    def prepare(records):
        run('prep.py',*[item[0] for item in records])
        for game,_,_ in records:
            if not (out/'features'/(game+'.npz')).exists():raise RuntimeError('Feature extraction failed for '+game)
    restore(rows[:76])
    prepare(rows[:52])
    if args.evaluate_only:
        (out/'v2').mkdir(exist_ok=True)
        for name in ['v2-motion.json','v2-position.json']:shutil.copyfile(REPORTS/name,out/'v2'/name)
    else:
        run('train_v2.py')
    prepare(rows[52:76])
    run('evaluate_v2.py')
    run('alerts.py')
    if args.evaluate_only:
        (out/'retry').mkdir(exist_ok=True)
        for name in ['hybrid-motion.json','hybrid-position.json']:shutil.copyfile(REPORTS/name,out/'retry'/name)
    else:
        run('retry.py')
    run('score_again.py')
    if args.evaluate_only:
        (out/'early').mkdir(exist_ok=True)
        shutil.copyfile(REPORTS/'early-settings.json',out/'early'/'early-settings.json')
    else:
        run('early.py','--fit')
    restore(rows[76:])
    prepare(rows[76:])
    run('early.py','--evaluate')
    print('Results',out/'early')
if __name__=='__main__':main()
