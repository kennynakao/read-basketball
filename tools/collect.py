#!/usr/bin/env python3
"""Collect archived SportVU games and index basketball film without fetching broadcasts."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import date
from urllib.error import HTTPError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

MIB = 1024 * 1024
ARCHIVE_DIRECTORY = "2016.NBA.Raw.SportVU.Game.Logs"
MIRRORS = (
    ("neilmj/BasketballData", ARCHIVE_DIRECTORY),
    ("linouk23/NBA-Player-Movements", "data/" + ARCHIVE_DIRECTORY),
)
ARCHIVE_NAME = re.compile(
    r"(\d{1,2})\.(\d{1,2})\.(201[56])\.([A-Z]{2,4})\.at\.([A-Z]{2,4})\.7z"
)
GAME_ID = re.compile(r"\d{10}")
SEED_ARCHIVES = {
    "12.23.2015.SAS.at.MIN.7z": "15a6f74bd6931f38eeda6744b99ea0c7a3b99a68ebf2db6fc09616f45451c6e8",
    "12.28.2015.MIN.at.SAS.7z": "60ca1924d1d813dbc24d5abd81426323a54576f4d5a2efc6bb73ad9d5b6853e9",
    "12.28.2015.SAC.at.GSW.7z": "1dfd798a1ec23472d26cf3e9d72f379178788cb24a2a550945f6aeaf20b3ee1b",
}
BARD = "https://huggingface.co/datasets/GabrieleGiudici/BARD"
BARD_CAPTIONS = BARD + "/resolve/37196c0f28f72c14c2923768eaaac1f9eee0515e/captions/caption.json"
BARD_SHA256 = "c7cc1ce2ae7fb226608b9ba25d209b5a39fdc91f29503bdb2e0761d7027a7131"
NBA_GAMES = "https://huggingface.co/datasets/choucsan/NBA_Games"
NBA_INDEX = NBA_GAMES + "/resolve/main/nba_games.jsonl"
FILM_STUDY = "https://www.nba.com/news/film-study-key-plays-actions-2022-playoffs"
FILM_EXAMPLES = (
    ("2022-03-29", "0022101131", "20220329_mil_3-man-1", "staggered_screen", "roll_lob"),
    ("2022-03-29", "0022101131", "20220329_mil_3-man-2", "staggered_screen", "pullup_three"),
    ("2022-04-05", "0022101189", "20220405_phx_spain-3", "spain_pick_and_roll", "back_screener_pop"),
    ("2022-04-08", "0022101210", "20220408_phx_spain-roll", "spain_pick_and_roll", "roll"),
    ("2022-04-08", "0022101210", "20220408_phx_spain-down", "spain_pick_and_roll", "role_reversal"),
)


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(MIB), b""):
            sha.update(chunk)
    return sha.hexdigest()


def jsonl(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
        staged = Path(scratch) / "manifest.jsonl"
        with staged.open("w", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        staged.replace(path)


def copy_bounded(source, dest, maximum):
    written = 0
    while True:
        chunk = source.read(MIB)
        if not chunk:
            return written
        written += len(chunk)
        if written > maximum:
            raise ValueError(f"Input exceeds {maximum // MIB} MiB")
        dest.write(chunk)


def fetch(url, target, maximum, check=None):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        if check:
            check(target)
        return target
    request = Request(url, headers={"User-Agent": "Basketball-Read-Collector/1.0"})
    with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
        staged = Path(scratch) / "download"
        for attempt in range(3):
            try:
                with urlopen(request, timeout=60) as response, staged.open("wb") as dest:
                    if not copy_bounded(response, dest, maximum):
                        raise ValueError("Empty response")
                break
            except OSError as error:
                if attempt == 2 or isinstance(error, HTTPError) and error.code not in (429, 500, 502, 503, 504):
                    raise
                time.sleep(2 ** attempt)
        if check:
            check(staged)
        try:
            os.link(staged, target)
        except FileExistsError:
            if check:
                check(target)
    return target


def archive_metadata(name):
    match = ARCHIVE_NAME.fullmatch(name)
    if not match:
        raise ValueError(f"Unexpected archive name: {name}")
    month, day, year, away, home = match.groups()
    return date(int(year), int(month), int(day)).isoformat(), away, home


def archive_urls(name):
    return [
        f"https://raw.githubusercontent.com/{repo}/master/{directory}/{quote(name)}"
        for repo, directory in MIRRORS
    ]


def discover(cache, offline):
    names = set()
    errors = []
    for repo, directory in MIRRORS:
        index = cache / (repo.split("/")[0] + "-sportvu-index.json")
        try:
            if not offline:
                fetch(f"https://api.github.com/repos/{repo}/git/trees/master?recursive=1",
                      index, 12 * MIB)
            with index.open(encoding="utf-8") as file:
                tree = json.load(file)
            if tree.get("truncated"):
                raise ValueError("Upstream returned a truncated Git tree")
            for item in tree["tree"]:
                parent, _, name = item["path"].rpartition("/")
                if parent == directory and ARCHIVE_NAME.fullmatch(name):
                    names.add(name)
            if names:
                return names
            errors.append(f"{repo}: no matching archive names")
        except (OSError, KeyError, ValueError) as error:
            errors.append(f"{repo}: {error}")
    raise ValueError("Could not discover SportVU archives. " + "; ".join(errors))


def verify_archive(path, name):
    with path.open("rb") as file:
        if file.read(6) != bytes.fromhex("377abcaf271c"):
            raise ValueError(f"{name}: missing 7-Zip header")
    sha = digest(path)
    if name in SEED_ARCHIVES and sha != SEED_ARCHIVES[name]:
        raise ValueError(f"{name}: archive differs from the pinned SHA-256")
    return sha


def acquire_archive(name, cache, offline):
    path = cache / name
    if path.is_file():
        return path, None
    if offline:
        raise ValueError(f"Archive missing from offline cache: {name}")
    errors = []
    for url in archive_urls(name):
        try:
            return fetch(url, path, 64 * MIB, lambda file: verify_archive(file, name)), url
        except (OSError, ValueError) as error:
            errors.append(f"{url}: {error}")
    raise ValueError("Could not fetch archive. " + "; ".join(errors))


def raw_metadata(path):
    # The SportVU header contains game ID, date and the first event's rosters.
    # Its raw event payload can exceed 100 MB even for a single game.
    with path.open("rb") as file:
        prefix = file.read(128 * 1024)
        file.seek(max(0, path.stat().st_size - 4096))
        tail = file.read().rstrip()
    payload = prefix.decode("utf-8", errors="replace")
    match = re.search(r'"events"\s*:\s*\[\s*\{', payload)
    if not match or not re.search(rb"\]\s*\}\s*$", tail):
        raise ValueError(f"{path.name}: missing SportVU event payload")
    header = json.loads(payload[:match.start()].rstrip().removesuffix(",") + "}")
    game_id = str(header["gameid"])
    if not GAME_ID.fullmatch(game_id):
        raise ValueError(f"{path.name}: invalid SportVU game ID")
    game_date = date.fromisoformat(header["gamedate"]).isoformat()
    first_event = payload[match.end():]
    teams = {}
    for key in ("visitor", "home"):
        roster = re.search(r'"' + key + r'"\s*:\s*\{', first_event)
        if not roster:
            raise ValueError(f"{path.name}: first event lacks {key} roster")
        team, _ = json.JSONDecoder().raw_decode(first_event[roster.end() - 1:])
        if not isinstance(team["players"], list):
            raise ValueError(f"{path.name}: invalid {key} roster")
        teams[key] = team["abbreviation"]
    return game_id, (game_date, teams["visitor"], teams["home"])


def extract(archive, dest):
    if not shutil.which("bsdtar"):
        raise ValueError("Install bsdtar (libarchive) to extract SportVU .7z files")
    members = subprocess.check_output(["bsdtar", "-tf", str(archive)], text=True).splitlines()
    if len(members) != 1 or not members[0].lower().endswith(".json"):
        raise ValueError(f"{archive.name}: expected exactly one JSON member")
    # Stream the sole member into a controlled path instead of extracting paths.
    with subprocess.Popen(["bsdtar", "-xOf", str(archive)], stdout=subprocess.PIPE) as process:
        try:
            with dest.open("wb") as file:
                if not copy_bounded(process.stdout, file, 500 * MIB):
                    raise ValueError(f"{archive.name}: empty JSON member")
        except Exception:
            process.kill()
            raise
        if process.wait():
            raise ValueError(f"{archive.name}: archive extraction failed")


def install_raw(source, out, expected=None):
    game_id, metadata = raw_metadata(source)
    if expected and metadata != expected:
        raise ValueError(f"{source.name}: archive name differs from internal game metadata")
    dest = out / f"{game_id}.json"
    sha = digest(source)
    if source.resolve() == dest.resolve():
        return game_id, metadata, sha
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=out) as scratch:
            staged = Path(scratch) / dest.name
            shutil.copyfile(source, staged)
            try:
                os.link(staged, dest)
            except FileExistsError:
                pass
    if digest(dest) != sha:
        raise ValueError(f"{dest.name}: different data already exists for this game ID")
    return game_id, metadata, sha


def collect_tracking(args):
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "manifest.jsonl"
    records = {row["game_id"]: row for row in jsonl(manifest)} if manifest.is_file() else {}
    raw = {}
    for directory in (args.out, args.cache):
        for path in sorted(directory.glob("*.json")):
            if not GAME_ID.fullmatch(path.stem):
                continue
            game_id, key = raw_metadata(path)
            if game_id != path.stem:
                raise ValueError(f"{path.name}: filename differs from internal game ID")
            raw[key] = (game_id, path)
    explicit = set(args.archive)
    names = explicit or {path.name for path in args.cache.glob("*.7z") if ARCHIVE_NAME.fullmatch(path.name)}
    if args.discover:
        names |= discover(args.cache, args.offline)
    archives = {archive_metadata(name): name for name in sorted(names)}
    # A collected JSON can satisfy a matching archive selection without a download.
    keys = set(archives) if explicit else set(raw) | set(archives)
    keys = sorted(key for key in keys if
                  (not args.from_date or key[0] >= args.from_date) and
                  (not args.to_date or key[0] <= args.to_date))
    if args.game:
        wanted = set(args.game)
        keys = [key for key in keys if key in raw and raw[key][0] in wanted]
        missing = wanted - {raw[key][0] for key in keys}
        if missing:
            raise ValueError(f"Game IDs not found in selected unpacked cache: {', '.join(sorted(missing))}")
    if args.seed is not None:
        keys.sort(key=lambda key: hashlib.sha256(f"{args.seed}|{key}".encode()).digest())
    if args.limit is not None:
        keys = keys[:args.limit]
    if not keys:
        raise ValueError("No SportVU games selected. Supply --cache, --archive, or --discover.")

    for key in keys:
        game_date, away, home = key
        name = archives.get(key)
        source_url = archive_urls(name)[0] if name else None
        archive_sha = None
        if key in raw:
            game_id, _, sha = install_raw(raw[key][1], args.out, key)
            previous = records.get(game_id, {})
            if previous and previous.get("sha256") != sha:
                raise ValueError(f"{game_id}: raw JSON differs from the existing manifest")
            name = name or previous.get("archive_name")
            if not name:
                candidate = f"{date.fromisoformat(game_date):%m.%d.%Y}.{away}.at.{home}.7z"
                name = candidate if candidate in SEED_ARCHIVES else None
            source_url = previous.get("source_url") or (archive_urls(name)[0] if name else None)
            archive_sha = previous.get("archive_sha256")
        else:
            archive, fetched_from = acquire_archive(name, args.cache, args.offline)
            source_url = fetched_from or source_url
            archive_sha = verify_archive(archive, name)
            with tempfile.TemporaryDirectory(dir=args.out) as scratch:
                staged = Path(scratch) / "game.json"
                extract(archive, staged)
                game_id, _, sha = install_raw(staged, args.out, key)
        relative = f"{game_id}.json"
        records[game_id] = {
            "game_id": game_id, "date": game_date, "away": away, "home": home,
            "relative_path": relative, "size_bytes": (args.out / relative).stat().st_size,
            "sha256": sha, "source": "nba-sportvu-2015-16",
            "source_url": source_url, "archive_name": name, "archive_sha256": archive_sha,
        }
        print(f"{game_date} {away} at {home} {game_id}", flush=True)
    write_jsonl(manifest, sorted(records.values(), key=lambda row: (row["date"], row["game_id"])))
    print(f"{len(keys)} selected games, {len(records)} total in {manifest}")


def validate_https(url):
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
        raise ValueError("Expected a public HTTPS URL without credentials")


def annotated_examples():
    for game_date, game_id, clip_id, action, outcome in FILM_EXAMPLES:
        yield {"clip_id": clip_id, "game_id": game_id, "date": game_date,
               "source": "nba-film-study", "source_url": FILM_STUDY,
               "video_url": f"https://cdn.nba.com/manage/2022/04/{clip_id}.gif",
               "annotations": {"action": action, "read": outcome},
               "usage": "view-link", "annotation_scope": "whole-clip"}


def acquire_index(url, target, limit, offline, expected_sha=None):
    def check(path):
        if expected_sha and digest(path) != expected_sha:
            raise ValueError(f"Unexpected SHA-256 for {path.name}")
    if offline and not target.is_file():
        raise ValueError(f"Missing offline metadata file: {target}")
    return fetch(url, target, limit, check)


def collect_videos(args):
    rows = {} if args.without_examples else {r["clip_id"]: r for r in annotated_examples()}
    for path in args.annotations:
        for row in jsonl(path):
            clip_id = row["clip_id"]
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", clip_id) or clip_id in rows:
                raise ValueError(f"Invalid or duplicate clip_id: {clip_id}")
            date.fromisoformat(row["date"])
            if not row["game_id"] or not row["source_url"]:
                raise ValueError(f"{clip_id}: missing game_id or source_url")
            validate_https(row["source_url"])
            if row.get("video_url"):
                validate_https(row["video_url"])
            bounds = [row.get(key) for key in ("start_s", "end_s")]
            if any(bound is not None for bound in bounds):
                valid = all(type(bound) in (int, float) and math.isfinite(bound) for bound in bounds)
                if not valid or not 0 <= bounds[0] < bounds[1]:
                    raise ValueError(f"{clip_id}: expected finite clip bounds 0 <= start_s < end_s")
            rows[clip_id] = {key: row[key] for key in (
                "clip_id", "game_id", "date", "source", "source_url", "video_url",
                "annotations", "annotation_scope", "start_s", "end_s"
            ) if key in row}
            rows[clip_id]["usage"] = "view-link"
    if args.nba_games:
        path = acquire_index(NBA_INDEX, args.out / "nba_games.jsonl", 8 * MIB, args.offline)
        for item in jsonl(path):
            validate_https(item["url"])
            clip_id = "nba-games-" + item["id"]
            # Published root index keys the video; official game IDs live in
            # the separate per-game metadata files and are not guessed here.
            rows[clip_id] = {
                "clip_id": clip_id, "game_id": None, "date": date.fromisoformat(item["date"][:10]).isoformat(),
                "source": "nba-games", "source_url": NBA_GAMES, "video_url": item["url"],
                "title": item["title"], "duration_s": item["duration"], "usage": "view-link",
            }
    if args.bard:
        path = acquire_index(BARD_CAPTIONS, args.out / "bard-captions.json", 64 * MIB,
                             args.offline, BARD_SHA256)
        print(f"BARD upstream captions saved at {path}", flush=True)
    for binding in args.local:
        clip_id, equals, path = binding.partition("=")
        if not equals or clip_id not in rows:
            raise ValueError("--local requires an existing clip_id=PATH annotation")
        media = Path(path)
        if not media.is_file() or not media.stat().st_size:
            raise ValueError(f"{clip_id}: missing or empty local media")
        if "local_sha256" in rows[clip_id]:
            raise ValueError(f"{clip_id}: duplicate local binding")
        rows[clip_id].update({"usage": "local-asset-fingerprinted", "local_sha256": digest(media),
                              "local_size_bytes": media.stat().st_size})
        print(f"Fingerprinted local media for {clip_id}", flush=True)
    manifest = args.out / "manifest.jsonl"
    write_jsonl(manifest, sorted(rows.values(), key=lambda row: (row["date"], row["clip_id"])))
    print(f"{len(rows)} clip and video references in {manifest}")


def positive_int(value):
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return count


def iso_date(value):
    return date.fromisoformat(value).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    tracking = commands.add_parser("tracking", help="Collect original SportVU game JSON")
    tracking.add_argument("--cache", type=Path, default=Path("data/archive-cache"))
    tracking.add_argument("--out", type=Path, default=Path("data/tracking"))
    tracking.add_argument("--offline", action="store_true", help="Use selected local files only")
    tracking.add_argument("--archive", action="append", default=[], metavar="NAME.7z",
                          help="Select an explicit named archive (repeatable)")
    tracking.add_argument("--discover", action="store_true", help="Read the public archive index")
    tracking.add_argument("--game", action="append", default=[], metavar="GAME_ID",
                          help="Filter unpacked games by ID (repeatable)")
    tracking.add_argument("--from-date", type=iso_date)
    tracking.add_argument("--to-date", type=iso_date)
    tracking.add_argument("--limit", type=positive_int)
    tracking.add_argument("--seed", type=int, help="Deterministic selection before applying --limit")
    tracking.set_defaults(run=collect_tracking)

    videos = commands.add_parser("videos", help="Index public links and optionally fetch label metadata")
    videos.add_argument("--out", type=Path, default=Path("data/film"))
    videos.add_argument("--offline", action="store_true", help="Use selected local files only")
    videos.add_argument("--without-examples", action="store_true")
    videos.add_argument("--annotations", type=Path, action="append", default=[], metavar="JSONL")
    videos.add_argument("--local", action="append", default=[], metavar="CLIP_ID=PATH",
                        help="Fingerprint authorized local media without copying it")
    videos.add_argument("--nba-games", action="store_true", help="Fetch the public full-game link index")
    videos.add_argument("--bard", action="store_true", help="Fetch pinned BARD caption metadata")
    videos.set_defaults(run=collect_videos)

    args = parser.parse_args()
    try:
        if hasattr(args, "from_date") and args.from_date and args.to_date and args.from_date > args.to_date:
            raise ValueError("--from-date is after --to-date")
        args.run(args)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"collect: {error}\n")


if __name__ == "__main__":
    main()
