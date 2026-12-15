#!/usr/bin/env python3
"""Build past-only action forecasts from checked broadcast foot and court marks."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

OFFENSE = ("H", "A", "B", "C", "D")
DEFENSE = ("X1", "X2", "X3", "X4", "X5")
ROLES = (*OFFENSE, *DEFENSE)
SOURCES = {
    "ha": "https://github.com/odera143/ShotVision/blob/main/examples/harden_to_allen/harden_to_allen_before.mp4",
    "second": "https://github.com/elijahzhao24/nba_3d_scene_reconstruction/blob/main/test_video_2.mp4",
}
DEMOS = (
    ("ha", "ha-pass", 54, "pass", "release"),
    ("ha", "ha-shot", 90, "shot", "shot"),
    ("second", "second-pass", 56, "pass", "release"),
    ("second", "second-shot", 120, "shot", "shot"),
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def hash_file(path):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ha_calibration(directory):
    # These lane corners are the independently marked coordinates in scene.cjs.
    # Unlike its derived transforms.json, no synthetic camera keyframes are loaded.
    script = (directory / "scene.cjs").read_text(encoding="utf-8")
    literal = script.split("const camera={", 1)[1].split("};", 1)[0]
    rows = re.findall(r"(?m)^\s*(\d+):\s*(\[\[.+?\]\]),?\s*$", literal)
    if not rows:
        raise ValueError("No independent HA camera anchors in scene.cjs.")
    corners = {
        int(frame): [[3 * x, 3 * y] for x, y in json.loads(array)]
        for frame, array in rows
    }
    for frame, row in read(directory / "forecast-calibration.json").items():
        corners[int(frame)] = row["imagePointsPixels"]
    return corners, [[0, 17], [19, 17], [19, 33], [0, 33]]


def manual_prefix(directory, source, key, cutoff):
    scene = read(directory / "scene.json")
    if key == "ha":
        cameras, court = ha_calibration(directory)
        width, height, fps = 1920, 1080, 30
        sources = ("scene.json", "scene.cjs", "forecast-calibration.json")
        court_note = "Far sideline y=0. Same attacking end across the clip."
    else:
        cameras = {int(frame): coords for frame, coords in scene["sceneCalibrationMarkersPixels"].items()}
        court = scene["calibrationMarkersFeet"]
        width, height, fps = (scene[field] for field in ("width", "height", "fps"))
        sources = ("scene.json", "marks.json", "film-feet.txt")
        court_note = "Near sideline y=0. Before the catch Green's inbound position is placed on that line."

    marks = []
    for row in scene["film"]:
        frame = row["frame"]
        if frame > cutoff:
            break
        if set(row["feet"]) != set(ROLES):
            raise ValueError(f"{key} frame {frame} does not mark all ten players; no location is imputed.")
        if frame < scene["release"]:
            handler = "H"
        elif frame >= scene["catch"]:
            handler = "A"
        else:
            handler = None
        marks.append({
            "frame": frame, "feet": row["feet"], "handler": handler,
            "inbound": key == "second" and frame < scene["release"],
            "uncertain": row.get("uncertainFeet", []),
        })
    if not marks or marks[-1]["frame"] != cutoff:
        raise ValueError(f"{key} needs a manually marked frame at cutoff {cutoff}.")
    if not marks[-1]["handler"]:
        raise ValueError("Cutoff must be set while a player visibly controls the ball.")
    ownership = [{"frame": 0, "handler": "H"}]
    if scene["release"] <= cutoff:
        ownership.append({"frame": scene["release"], "handler": None})
    if scene["catch"] <= cutoff:
        ownership.append({"frame": scene["catch"], "handler": "A"})
    result = {
        "schemaVersion": 1,
        "clip": key,
        "fps": fps,
        "imageSize": [width, height],
        "cutoffFrame": cutoff,
        "courtFeet": [94, 50],
        "attackingRim": [5.25, 25],
        "courtNote": court_note,
        "annotationNote": (
            "Player feet and court corners are hand-marked. Occlusion and projection error reduce "
            "precision. Some Indiana sideline locations are approximate and C/D are role labels."
        ),
        "laneFeet": court,
        "cameraAnchors": {str(n): p for n, p in sorted(cameras.items()) if n <= cutoff},
        "players": [
            {"id": role, "name": scene["roster"][role], "team": "CLE" if role in OFFENSE else (
                "BKN" if key == "ha" else "IND"
            )}
            for role in ROLES
        ],
        "marks": marks,
        "observedOwnership": ownership,
        "source": {
            "referenceUrl": SOURCES[key],
            "sha256": hash_file(source) if source.is_file() else None,
            "annotationFiles": {name: hash_file(directory / name) for name in sources},
        },
    }
    return result, scene


def homography(pixels, court):
    matrix = []
    target = []
    for (x, y), (u, v) in zip(pixels, court):
        matrix.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        matrix.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        target.extend((u, v))
    params = np.linalg.solve(matrix, target)
    return np.append(params, 1).reshape(3, 3)


def interpolate(t, marks, values):
    j = bisect_right(marks, t)
    if j == 0:
        return values[0]
    if j == len(marks):
        return values[-1]
    f = (t - marks[j - 1]) / (marks[j] - marks[j - 1])
    return values[j - 1] * (1 - f) + values[j] * f


def to_input(geometry, history, sample_hz, require_owner=False):
    cutoff = geometry["cutoffFrame"]
    fps = geometry["fps"]
    camera = sorted((int(n), np.array(v, dtype=float)) for n, v in geometry["cameraAnchors"].items())
    rows = geometry["marks"]
    mark_times = [row["frame"] for row in rows]
    camera_times, anchors = zip(*camera)
    owners = geometry["observedOwnership"]
    control_times = [row["frame"] for row in owners]
    if any(t > cutoff for t in (*camera_times, *mark_times, *control_times)):
        raise ValueError("A geometry input contains an observation after its cutoff.")
    if mark_times[-1] != cutoff or mark_times != sorted(set(mark_times)) or not camera:
        raise ValueError("Geometry needs increasing manual observations ending exactly at the cutoff.")
    raw = []
    bounded = 0
    for row in rows:
        lane = interpolate(row["frame"], camera_times, anchors)
        transform = homography(lane, geometry["laneFeet"])
        points = np.asarray([(*row["feet"][role], 1) for role in ROLES], dtype=float)
        projected = points @ transform.T
        feet = projected[:, :2] / projected[:, 2:]
        if not np.isfinite(feet).all():
            raise ValueError(f"Foot calibration failed at source frame {row['frame']}.")
        if row.get("inbound"):
            feet[0, 1] = 0
        bounded += int(np.count_nonzero(np.any((feet < [0, 0]) | (feet > [94, 50]), axis=1)))
        raw.append(np.clip(feet, [0, 0], [94, 50]))

    step = fps / min(fps, sample_hz)
    available = min(history * fps, cutoff - mark_times[0])
    frame_times = sorted({
        cutoff - int(round(step * n)) for n in range(math.floor(available / step) + 1)
    })
    frames = []
    for n in frame_times:
        pos = interpolate(n, mark_times, raw)
        owner = owners[bisect_right(control_times, n) - 1]["handler"]
        if require_owner and not owner:
            continue
        frames.append({
            "t": round((n - cutoff) / fps, 6),
            "clock": None,
            "ball": None,
            "players": pos.round(4).tolist(),
            "handler": owner,
            "offense": "CLE",
        })
    if len(frames) < 2 or frames[-1]["t"] != 0 or frames[0]["t"] > -.79:
        raise ValueError("Need at least 0.8 seconds of history ending at a known ball handler.")
    return {
        "players": geometry["players"],
        "cutoffTime": 0,
        "frames": frames,
    }, bounded


def prep(shot, out, history, sample_hz):
    if not shot.is_dir():
        raise ValueError("The original demo annotation folders are separate. Supply --shots, or use convert with an exported geometry JSON.")
    out.mkdir(parents=True, exist_ok=True)
    notes = []
    for key, name, cutoff, observed, event_type in DEMOS:
        geometry, scene = manual_prefix(shot / key, shot / f"{key}.mp4", key, cutoff)
        model_input, clipped = to_input(geometry, history, sample_hz)
        fps = geometry["fps"]
        write(out / (name + ".geometry.json"), geometry)
        write(out / (name + ".input.json"), model_input)
        notes.append({
            "id": name,
            "shotClip": key,
            "video": SOURCES[key],
            "fps": fps,
            "cutoffFrame": cutoff,
            "cutoffSeconds": round(cutoff / fps, 6),
            "leadsTo": observed,
            "eventFrame": scene[event_type],
            "eventSeconds": round(scene[event_type] / fps, 6),
            "leadSeconds": round((scene[event_type] - cutoff) / fps, 6),
            "replayFrames": {field: scene[field] for field in ("release", "catch", "shot", "rim", "end")},
            "outcome": scene["outcome"],
            "isInbound": key == "second" and observed == "pass",
            "releaseTimingNote": "Frame timings are manually estimated; footage predictions are retrospective demonstrations.",
            "historySeconds": abs(model_input["frames"][0]["t"]),
            "observations": len(model_input["frames"]),
            "manualSnapshots": len(geometry["marks"]),
            "boundedFootMarks": clipped,
            "geometry": name + ".geometry.json",
            "modelInput": name + ".input.json",
        })
        print(name, f"cutoff f{cutoff}; {len(model_input['frames'])} prefix frames; "
              f"{(scene[event_type] - cutoff) / fps:.3f}s to {observed}")
    write(out / "manifest.json", notes)


def score_examples(path, forecast, weights):
    manifest = read(path / "manifest.json")
    outputs = []
    model_hash = hash_file(weights)
    for item in manifest:
        model_input = path / Path(item["modelInput"]).name
        command = [sys.executable, "-B", str(forecast), "predict", "--weights", str(weights),
                   "--input", str(model_input)]
        run = subprocess.run(command, capture_output=True, text=True, check=True, timeout=90)
        prediction = json.loads(run.stdout)
        write(path / (item["id"] + ".prediction.json"), prediction)
        outputs.append({
            "id": item["id"],
            "cutoffFrame": item["cutoffFrame"],
            "leadSeconds": item["leadSeconds"],
            "eventSeenAfterCut": item["leadsTo"],
            "isInbound": item["isInbound"],
            "prediction": prediction,
        })
        print(item["id"], json.dumps(prediction, ensure_ascii=False, separators=(",", ":")))
    write(path / "predictions.json", {"weightsSha256": model_hash, "examples": outputs})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    prepare = modes.add_parser("prepare", help="Extract the four demos from the original annotation folders")
    source = prepare.add_mutually_exclusive_group()
    source.add_argument("--shots", type=Path, help="Directory containing the ha and second annotation folders")
    source.add_argument("--workspace", type=Path, help="Workspace containing work/shot with the original annotations")
    prepare.add_argument("--out", type=Path, required=True)
    convert = modes.add_parser("convert", help="Recreate one model input from exported geometry alone")
    convert.add_argument("geometry", type=Path)
    convert.add_argument("output", type=Path)
    convert.add_argument("--require-owner", action="store_true", help="Omit observed in-flight frames with no handler")
    score = modes.add_parser("score", help="Run frozen action weights on the prepared prefixes")
    score.add_argument("folder", type=Path)
    score.add_argument("--weights", type=Path, required=True)
    score.add_argument("--forecast", type=Path, default=Path(__file__).resolve().parents[1] / "src" / "forecast.py")
    for mode in (prepare, convert):
        mode.add_argument("--history", type=float, default=1.0, help="History length in source seconds")
        mode.add_argument("--sample-hz", type=float, default=15, help="Interpolated input sampling rate")
    args = parser.parse_args()
    if args.mode != "score" and (not math.isfinite(args.history) or args.history < .8
                                 or not math.isfinite(args.sample_hz) or args.sample_hz < 10):
        parser.error("Provide at least 0.8 seconds of history and at least 10 samples per second.")
    try:
        if args.mode == "prepare":
            root = args.workspace or Path(__file__).resolve().parents[2]
            prep((args.shots or root / "work" / "shot").resolve(), args.out, args.history, args.sample_hz)
        elif args.mode == "score":
            score_examples(args.folder, args.forecast, args.weights)
        else:
            doc, _ = to_input(read(args.geometry), args.history, args.sample_hz, args.require_owner)
            write(args.output, doc)
    except subprocess.CalledProcessError as exc:
        sys.exit(f"Forecast failed ({exc.returncode}): {exc.stderr.strip()}")
    except (OSError, ValueError, KeyError, np.linalg.LinAlgError, subprocess.TimeoutExpired) as exc:
        sys.exit(f"Film input error: {exc}")


if __name__ == "__main__":
    main()
