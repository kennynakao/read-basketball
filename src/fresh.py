#!/usr/bin/env python3
"""Collect the first six verified unseen SportVU games from Jan 12–20, 2016."""

import argparse
from datetime import datetime, date
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory


COUNT = 6
START, END = date(2016, 1, 12), date(2016, 1, 20)
ARCHIVE = re.compile(r"(\d{2}\.\d{2}\.\d{4})\.[A-Z]{2,4}\.at\.[A-Z]{2,4}\.7z")
GAME_FILE = re.compile(r"(00215\d{5})\.json")
SOURCE = "https://raw.githubusercontent.com/linouk23/NBA-Player-Movements/"


def select(listing, excluded):
    candidates = {}
    for entry in listing:
        name = entry["name"]
        match = ARCHIVE.fullmatch(name)
        if not match or name in excluded or entry["size"] <= 2_000_000:
            continue
        day = datetime.strptime(match[1], "%m.%d.%Y").date()
        if START <= day <= END:
            row = {**entry, "date": day.isoformat()}
            if name in candidates and candidates[name] != row:
                raise ValueError(f"Conflicting entries for {name}")
            candidates[name] = row
    return sorted(candidates.values(), key=lambda row: (row["date"], row["name"]))


def prior_names(files):
    names = set()
    for path in files:
        for word in path.read_text().split():
            if ARCHIVE.fullmatch(word) or GAME_FILE.fullmatch(word):
                names.add(word)
    return names


def fetch(entry, data, prior):
    import py7zr
    import requests

    url = entry["download_url"]
    if not url.startswith(SOURCE) or not url.endswith("/" + entry["name"]):
        raise ValueError("Unexpected source URL")
    response = requests.get(url, timeout=(10, 55), allow_redirects=False)
    response.raise_for_status()
    payload = response.content
    if len(payload) != entry["size"]:
        raise ValueError("Download size disagrees with listing")
    digest = hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()
    if digest != entry["sha"]:
        raise ValueError("Git blob SHA-1 mismatch")
    with TemporaryDirectory(prefix=".fresh-", dir=data) as directory:
        workspace = Path(directory)
        archive = workspace / entry["name"]
        archive.write_bytes(payload)
        with py7zr.SevenZipFile(archive) as source:
            members = source.getnames()
            match = GAME_FILE.fullmatch(members[0]) if len(members) == 1 else None
            if not match:
                raise ValueError("Expected one regular-season SportVU JSON member")
            member = members[0]
            if member in prior or (data / member).exists():
                return {"status": "previously-listed", "gameId": match[1], "file": member}
            source.extractall(path=workspace)
        tracking = workspace / member
        if tracking.is_symlink() or not tracking.is_file():
            raise ValueError("Archive member is not a regular file")
        with tracking.open("rb") as handle:
            header = handle.read(128 * 1024)
        events = re.search(rb'"events"\s*:\s*\[\s*\{', header)
        if not events:
            raise ValueError("No SportVU events found")
        metadata = json.loads(header[:events.start()].rstrip().removesuffix(b",") + b"}")
        if str(metadata.get("gameid")) != match[1] or metadata.get("gamedate") != entry["date"]:
            raise ValueError("Embedded game ID or date disagrees with the listing")
        os.link(tracking, data / member)
    return {"status": "verified", "gameId": match[1], "file": member}


def save(path, manifest):
    staged = path.with_name(path.name + ".tmp")
    staged.write_text(json.dumps(manifest, indent=2) + "\n")
    staged.replace(path)


def run(args):
    listings = args.exclude or ([Path("games.txt")] if Path("games.txt").is_file() else [])
    prior = prior_names(listings)
    candidates = select(json.loads(args.listing.read_text()), prior)
    order = [{"date": row["date"], "archive": row["name"], "sha": row["sha"]} for row in candidates]
    if args.dry_run:
        print(json.dumps(order, indent=2))
        return 0

    manifest = {"dateRange": [START.isoformat(), END.isoformat()], "targetCount": COUNT,
                "candidateOrder": order, "attempts": [], "selected": []}
    if args.manifest.exists():
        manifest = json.loads(args.manifest.read_text())
        if manifest["candidateOrder"] != order:
            raise ValueError("Existing manifest has a different candidate list")
        if any(not (args.data / row["file"]).is_file() for row in manifest["selected"]):
            raise ValueError("A previously verified manifest game is missing from the data directory")
    args.data.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    attempted = {row["archive"] for row in manifest["attempts"] if row["status"] != "attempting"}
    save(args.manifest, manifest)
    for entry, identity in zip(candidates, order):
        if len(manifest["selected"]) >= COUNT:
            break
        if entry["name"] in attempted:
            continue
        attempt = {**identity, "status": "attempting"}
        manifest["attempts"].append(attempt)
        save(args.manifest, manifest)
        try:
            attempt.update(fetch(entry, args.data, prior))
        except Exception as error:
            attempt.update(status="failed", error=f"{type(error).__name__}: {error}")
        if attempt["status"] == "verified":
            manifest["selected"].append(attempt)
        save(args.manifest, manifest)
        print(entry["name"], attempt["status"], attempt.get("file", attempt.get("error", "")), flush=True)
    print(f"Verified {len(manifest['selected'])}/{COUNT}. Manifest: {args.manifest}", flush=True)
    return int(len(manifest["selected"]) != COUNT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listing", type=Path, default=Path("games.json"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--manifest", type=Path, default=Path("fresh-manifest.json"))
    parser.add_argument("--exclude", type=Path, action="append", help="Prior archive/game text manifest; defaults to ./games.txt when present")
    parser.add_argument("--dry-run", action="store_true", help="Print the deterministic candidate order without downloading")
    raise SystemExit(run(parser.parse_args()))


if __name__ == "__main__":
    main()
