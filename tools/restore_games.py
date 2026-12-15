#!/usr/bin/env python3
"""Recreate the two Azure training inputs from the exact public archive list."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from collect import acquire_archive, archive_metadata, extract, raw_metadata, verify_archive

REPORTS = Path(__file__).resolve().parents[1] / "reports"
def read(name):
    return json.loads((REPORTS/name).read_text())

def datasets():
    cloud, tactical = read("cloud.json"), read("tactic.json")
    return {"actions":set(cloud["trainingGames"]+cloud["holdoutGames"]),
            "patterns":set(tactical["training"]) | set(tactical["holdout"]["games"])}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("data/azure"))
    parser.add_argument("--offline",action="store_true")
    parser.add_argument("--dry-run",action="store_true")
    args=parser.parse_args()
    groups=datasets()
    index={}
    for line in (REPORTS/"games.txt").read_text().splitlines():
        archive,member,blob=line.split()
        archive_metadata(archive)
        if not member.endswith(".json") or not member[:-5].isdecimal():
            raise ValueError("Invalid game in manifest")
        index[member[:-5]]=archive,blob
    ids=set.union(*groups.values())
    if len(index)!=66 or len(ids)!=64 or not ids.issubset(index):
        raise ValueError("Unexpected games in release manifest")
    print("Included",len(ids),"Excluded",sorted(set(index)-ids))
    if args.dry_run:
        return
    cache=args.root/"archives"
    cache.mkdir(parents=True,exist_ok=True)
    for group in groups:
        path=args.root/group
        path.mkdir(exist_ok=True)
        if any(p.stem not in groups[group] for p in path.glob("*.json")):
            raise ValueError(f"Use a clean destination for {group}.")
    for game in sorted(ids):
        archive,sha=index[game]
        file,_=acquire_archive(archive,cache,args.offline)
        verify_archive(file,archive)
        payload=file.read_bytes()
        digest=hashlib.sha1(b"blob "+str(len(payload)).encode()+b"\x00"+payload).hexdigest()
        if digest!=sha:
            raise ValueError("Archive differs from recorded Git blob "+archive)
        out=args.root/"actions"/(game+".json")
        temp=out.with_suffix(".part")
        extract(file,temp)
        if raw_metadata(temp)[0]!=game:
            raise ValueError("Unexpected game ID inside "+archive)
        temp.replace(out)
        if game in groups["patterns"]:
            target=args.root/"patterns"/out.name
            if not target.is_symlink() and target.exists():
                raise FileExistsError(target)
            if not target.is_symlink():
                target.symlink_to(Path("..")/"actions"/out.name)
            if not os.path.samefile(out,target):
                raise ValueError("Unexpected input link "+str(target))
        print(game,flush=True)

if __name__=="__main__":
    main()
