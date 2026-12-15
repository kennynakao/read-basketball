#!/usr/bin/env python3
"""Create two checked READ observations from an offline video prefix."""
import argparse
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
import json
import math
from pathlib import Path
import tempfile

import cv2
import numpy as np

from appearance import TeamColors, jersey_signature
from detector import V8
from tracker import Observation, Tracker, foot

OFFENSE = ["H", "A", "B", "C", "D"]
DEFENSE = ["X1", "X2", "X3", "X4", "X5"]
ROLES = OFFENSE + DEFENSE
COURT_SIZE = np.array([94.0, 50.0])
SCHEMA = "read-video-prefix-v1"


def read_json(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return data


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8",
                                         delete=False) as output:
            temporary = Path(output.name)
            json.dump(data, output, indent=2, allow_nan=False)
            output.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def require_integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    return value


def check_distinct_paths(output, *inputs):
    if any(output.resolve() == input_path.resolve() for input_path in inputs if input_path is not None):
        raise ValueError("Use a separate path for the output")


@contextmanager
def open_prefix(path, start, cutoff, history):
    """Yield only permitted frames, in order. The cutoff is inclusive."""
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open the video: {path}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("The video must declare a valid constant frame rate")
        gap = math.ceil(fps * 0.5) if history is None else history
        if not 0.4 <= gap / fps <= 0.95:
            raise ValueError("The two snapshots must be separated by 0.4–0.95 seconds")
        prior = cutoff - gap
        if start < 0 or prior < start:
            raise ValueError("Choose a start frame at or before the history frame")

        def frames():
            for index in range(cutoff + 1):
                if index < start:
                    if not capture.grab():
                        raise ValueError(f"Video stopped before frame {index}")
                    continue
                ok, image = capture.read()
                if not ok:
                    raise ValueError(f"Video stopped before frame {index}")
                yield index, image

        yield fps, prior, frames()
    finally:
        capture.release()


def project(matrix, point):
    vector = np.asarray(matrix, dtype=float) @ [*point, 1]
    if not np.all(np.isfinite(vector)) or abs(vector[2]) < 1e-8:
        raise ValueError("This point cannot be projected onto the court from the given calibration")
    return vector[:2] / vector[2]


def fit_homography(entry):
    source = np.asarray(entry["imagePoints"], dtype=float)
    destination = np.asarray(entry["courtPoints"], dtype=float)
    if (source.ndim != 2 or source.shape != destination.shape or source.shape[1] != 2 or
            len(source) < 4 or not np.isfinite(source).all() or not np.isfinite(destination).all()):
        raise ValueError("Each calibration needs at least four paired finite [x,y] points")
    for points in (source, destination):
        if cv2.contourArea(cv2.convexHull(points.astype("float32"))) <= 1e-4:
            raise ValueError("Calibration points must span a quadrilateral on the floor")
    if np.any(destination < 0) or np.any(destination > COURT_SIZE):
        raise ValueError("Court landmarks must be inside the 94 × 50 ft court")
    matrix, _ = cv2.findHomography(source, destination, 0)
    if matrix is None or not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) != 3:
        raise ValueError("Degenerate camera-to-court calibration")
    error = max(float(np.linalg.norm(project(matrix, point) - target))
                for point, target in zip(source, destination))
    if error > 2.0:
        raise ValueError(f"Landmarks disagree by as much as {error:.1f} ft. Check their order and positions")
    return matrix


class Calibration:
    def __init__(self, config, cutoff):
        self.image_size = config.get("imageSize")
        self.keys = []
        for entry in config.get("keyframes", []):
            index = require_integer(entry["frame"], "Calibration frame")
            if index > cutoff:
                raise ValueError("Calibration includes an image after the cutoff")
            if self.keys and index <= self.keys[-1][0]:
                raise ValueError("Calibration frames must be strictly increasing")
            self.keys.append((index, fit_homography(entry)))

    def matrix_for(self, index):
        # Holding the last available map forward keeps each frame causal.
        for origin, matrix in reversed(self.keys):
            if origin <= index:
                return origin, matrix
        return None, None

    def validate_size(self, width, height):
        if self.image_size is not None and self.image_size != [width, height]:
            raise ValueError(f"Calibration expects {self.image_size}, received {[width, height]}")


def draw_review(path, image, records):
    canvas = image.copy()
    height, width = canvas.shape[:2]
    font = max(0.55, min(width, height) / 900)
    thickness = max(1, round(font * 2))
    for record in records:
        x, y, w, h = np.asarray(record["bbox"]) * [width, height, width, height]
        color = {"A": (245, 206, 66), "B": (100, 180, 255), "unknown": (160, 225, 160)}[record["teamHint"]]
        anchor = tuple(map(round, record["imageFoot"]))
        cv2.rectangle(canvas, (round(x), round(y)), (round(x+w), round(y+h)), color, thickness)
        cv2.circle(canvas, anchor, thickness + 2, color, -1)
        origin = (round(x), max(20, round(y)-5))
        label = str(record["id"])
        cv2.putText(canvas, label, origin, cv2.FONT_HERSHEY_SIMPLEX, font, (0, 0, 0), thickness+3)
        cv2.putText(canvas, label, origin, cv2.FONT_HERSHEY_SIMPLEX, font, color, thickness)
    write_image(path, canvas)


def write_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise ValueError(f"Could not write image: {path}")


def observe_players(detector, tracker, image, uniforms, index, fps, matrix, min_height, max_height):
    height, width = image.shape[:2]
    observations = []
    for box, confidence in detector(image)[0]:
        if not min_height <= box[3] <= max_height:
            continue
        image_foot = foot(box) * [width, height]
        if matrix is not None:
            try:
                point = project(matrix, image_foot)
            except ValueError:
                continue
            if np.any(point < -2.0) or np.any(point > COURT_SIZE+2.0):
                continue
        color, histogram = jersey_signature(image, box)
        observations.append(Observation(box, confidence, color, histogram, uniforms.score(color)))
    records = []
    for track in tracker.update(observations, index / fps):
        box = track.observation.bbox
        image_foot = foot(box) * [width, height]
        point = project(matrix, image_foot) if matrix is not None else None
        records.append({
            "id": track.id,
            "bbox": box.round(6).tolist(),
            "imageFoot": image_foot.round(3).tolist(),
            "courtFoot": point.round(4).tolist() if point is not None else None,
            "confidence": round(track.observation.confidence, 4),
            "teamHint": track.team,
            "observed": True,
        })
    return records


def track_video(args):
    check_distinct_paths(args.out, args.video, args.model, args.calibration)
    person_limit, new_limit = args.confidence, args.new_track_confidence
    if not 0 < person_limit <= new_limit <= 1:
        raise ValueError("Require 0 < confidence <= new-track-confidence <= 1")
    if not 0 < args.min_height <= args.max_height <= 1:
        raise ValueError("Player box height bounds must be positive fractions in order")
    config = read_json(args.calibration) if args.calibration else {}
    calibration = Calibration(config, args.cut_frame)
    uniforms = TeamColors(config)
    detector = V8(args.model, person_floor=person_limit, ball_floor=1.0)
    tracker = Tracker(new_limit)
    samples = []
    size = None
    with open_prefix(args.video, args.start_frame, args.cut_frame, args.history_frames) as (fps, prior, prefix):
        for index, image in prefix:
            width, height = image.shape[1], image.shape[0]
            calibration.validate_size(width, height)
            if size is not None and size != [width, height]:
                raise ValueError("Frame size changed in the selected video interval")
            size = [width, height]
            if index not in (prior, args.cut_frame) and (index - args.start_frame) % args.stride:
                continue
            reference, matrix = calibration.matrix_for(index)
            records = observe_players(detector, tracker, image, uniforms, index, fps, matrix,
                                      args.min_height, args.max_height)
            if args.review_dir and index in (prior, args.cut_frame):
                draw_review(args.review_dir / f"tracks-{index}.jpg", image, records)
            samples.append({
                "frame": index, "t": round(index / fps, 8), "players": records,
                "calibrationFrame": reference, "imageToCourt": matrix.tolist() if matrix is not None else None,
            })
    document = {
        "schema": SCHEMA, "fps": fps, "imageSize": size, "startFrame": args.start_frame,
        "priorFrame": prior, "cutFrame": args.cut_frame, "model": "COCO YOLOv8n, OpenCV DNN",
        "modelSha256": sha256(args.model.read_bytes()).hexdigest(), "frames": samples,
    }
    write_json(args.out, document)
    print(f"Tracked {len(samples)} frames through {args.cut_frame}. Endpoints: {prior}, {args.cut_frame}")


def stills(args):
    with open_prefix(args.video, args.start_frame, args.cut_frame, args.history_frames) as (_, prior, prefix):
        for index, image in prefix:
            if index in (prior, args.cut_frame):
                write_image(args.out_dir / f"frame-{index}.png", image)


def evidence_for(label, frame, assignments, width, height, notes):
    index = frame["frame"]
    override = assignments.get("frameOverrides", {}).get(str(index), {}).get(label)
    selection = assignments.get("roles", {}).get(label) if override is None else override
    matrix = frame["imageToCourt"]
    if matrix is None or frame["calibrationFrame"] > index:
        raise ValueError(f"Frame {index} needs a calibration available at or before that frame")

    if isinstance(selection, dict) and set(selection) == {"imageFoot"}:
        xy = np.asarray(selection["imageFoot"], dtype=float)
        if xy.shape != (2,) or not np.isfinite(xy).all() or np.any(xy < 0) or np.any(xy > [width, height]):
            raise ValueError(f"{label} at frame {index}: imageFoot must be an observed in-frame pixel point")
        point = project(matrix, xy)
        notes[label] = {"source": "human-marked", "imageFoot": xy.tolist()}
    else:
        identifier = require_integer(selection, f"Track ID for {label} at frame {index}", minimum=1)
        match = next((p for p in frame["players"] if p["id"] == identifier and p["observed"] is True), None)
        if match is None:
            raise ValueError(f"{label} at frame {index}: ID {identifier} has no detection; check film or abstain")
        point = project(matrix, match["imageFoot"])
        notes[label] = {"source": "yolo-observation", "trackId": identifier}

    if np.any(point < -0.35) or np.any(point > COURT_SIZE + 0.35):
        raise ValueError(f"{label} at frame {index} projects outside the court; check assignment or calibration")
    return np.clip(point, 0, COURT_SIZE).round(4).tolist()


def make_snapshot(analysis, assignments):
    if analysis.get("schema") != SCHEMA:
        raise ValueError("Use prefix tracks produced by this tool")
    cutoff = require_integer(analysis["cutFrame"], "Cutoff frame")
    prior = require_integer(analysis["priorFrame"], "Prior frame")
    fps = analysis["fps"]
    if not math.isfinite(fps) or fps <= 0 or not 0.4 <= (cutoff - prior) / fps <= 0.95:
        raise ValueError("Expected two snapshot frames 0.4–0.95 s apart")
    samples = analysis["frames"]
    indices = [require_integer(f["frame"], "Track frame") for f in samples]
    if indices != sorted(set(indices)) or any(index > cutoff for index in indices):
        raise ValueError("Expected unique chronological tracking records confined to the prefix")
    if any(frame["calibrationFrame"] is not None and frame["calibrationFrame"] > frame["frame"]
           for frame in samples):
        raise ValueError("A tracking record uses future calibration")
    if prior not in indices or cutoff not in indices:
        raise ValueError("Need both requested endpoint observations")
    if set(assignments)-{"handler", "roles", "frameOverrides", "names"}:
        raise ValueError("Unrecognized assignments field")
    if set(assignments.get("roles", {})) - set(ROLES):
        raise ValueError("Unrecognized role in assignments")
    handler = assignments["handler"]
    if handler not in OFFENSE:
        raise ValueError("Manually select a known offensive ball handler")
    for frame, overrides in assignments.get("frameOverrides", {}).items():
        if frame not in (str(prior), str(cutoff)) or set(overrides) - set(ROLES):
            raise ValueError("Only known roles at the two endpoints may be overridden")
    width, height = analysis["imageSize"]
    inputs, report = [], {}
    for index in (prior, cutoff):
        record = samples[indices.index(index)]
        notes = {}
        players = {role: evidence_for(role, record, assignments, width, height, notes) for role in ROLES}
        selected = [note["trackId"] for note in notes.values() if note["source"] == "yolo-observation"]
        if len(selected) != len(set(selected)):
            raise ValueError(f"Frame {index} assigns one track to multiple roles")
        if any(count > 1 for count in Counter(tuple(point) for point in players.values()).values()):
            raise ValueError(f"Frame {index} assigns identical court poses to multiple roles")
        inputs.append({"t": round((index-cutoff) / fps, 8), "players": players})
        report[str(index)] = notes
    case = {"offense": OFFENSE, "defense": DEFENSE, "handler": handler, "frames": inputs}
    if "names" in assignments:
        names = assignments["names"]
        if not isinstance(names, dict) or set(names) - set(ROLES) or not all(isinstance(v, str) for v in names.values()):
            raise ValueError("names must map roles to strings")
        case["names"] = names
    return case, report


def snapshot(args):
    check_distinct_paths(args.out, args.tracks, args.assignments)
    if args.report:
        check_distinct_paths(args.report, args.out, args.tracks, args.assignments)
    case, report = make_snapshot(read_json(args.tracks), read_json(args.assignments))
    write_json(args.out, case)
    if args.report:
        write_json(args.report, report)


def add_video_args(parser):
    parser.add_argument("video", type=Path)
    parser.add_argument("--cut-frame", type=lambda v: require_integer(int(v), "Cutoff"), required=True,
                        help="Exact last permitted frame, zero-based and inclusive")
    parser.add_argument("--start-frame", type=lambda v: require_integer(int(v), "Start frame"), default=0,
                        help="First frame to use, after any shot change")
    parser.add_argument("--history-frames", type=lambda v: require_integer(int(v), "History frames", 1),
                        help="Frames between observations. Default: round half a second up to a whole frame")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preview = commands.add_parser("stills", help="Extract exact endpoints for landmark marking")
    add_video_args(preview)
    preview.add_argument("--out-dir", type=Path, required=True)
    review = commands.add_parser("track", help="Run YOLO on prefix frames and expose observed track IDs")
    add_video_args(review)
    review.add_argument("--calibration", type=Path)
    review.add_argument("--model", type=Path, required=True, help="Local static YOLOv8n COCO ONNX export")
    review.add_argument("--stride", type=lambda v: require_integer(int(v), "Stride", 1), default=3)
    review.add_argument("--confidence", type=float, default=0.12)
    review.add_argument("--new-track-confidence", type=float, default=0.30)
    review.add_argument("--min-height", type=float, default=0.045)
    review.add_argument("--max-height", type=float, default=0.85)
    review.add_argument("--review-dir", type=Path)
    review.add_argument("--out", type=Path, required=True)
    export = commands.add_parser("snapshot", help="Resolve ten reviewed roles and export READ input")
    export.add_argument("tracks", type=Path)
    export.add_argument("--assignments", type=Path, required=True)
    export.add_argument("--out", type=Path, required=True)
    export.add_argument("--report", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(4)
    try:
        {"stills": stills, "track": track_video, "snapshot": snapshot}[args.command](args)
    except (OSError, ValueError, KeyError, TypeError, cv2.error) as error:
        parser.exit(1, f"Vision conversion failed: {error}\n")


if __name__ == "__main__":
    main()
