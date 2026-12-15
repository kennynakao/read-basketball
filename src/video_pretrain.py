#!/usr/bin/env python3
"""Offline-feature benchmark on a fixed prefix of real BARD basketball clips."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
import math
import os
from pathlib import Path, PurePosixPath
import random
import re
import shutil
import tempfile
from urllib.parse import quote, unquote, urlsplit

import cv2
import numpy as np
import requests
import sklearn
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

VERSION = "bard-prefix-v1"
MAX_BYTES = 48 * 1024 * 1024
FEATURE_HZ = 10
GRID = (32, 18)
SEED = 19041
TARGET = re.compile(r"\b([23])\s*(?:PT|POINT)\s*(?:[- ]\s*)?SHOT\b", re.I)


def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         delete=False) as out:
            temp = Path(out.name)
            json.dump(obj, out, indent=2, allow_nan=False)
            out.write("\n")
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def first_label(row):
    try:
        caption = row["conversations"][1]["value"]
        first = next(line.strip() for line in caption.splitlines() if line.strip())
    except (KeyError, IndexError, AttributeError, TypeError, StopIteration):
        return None
    match = TARGET.search(first)
    return match.group(1) + "PT" if match else "other"


def build_sample(data, args):
    games = defaultdict(list)
    seen = set()
    for row in data:
        video = row.get("video")
        if not isinstance(video, str) or PurePosixPath(video).suffix.lower() != ".mp4":
            continue
        path = PurePosixPath(video)
        if len(path.parts) != 2 or any(p in (".", "..", "/") for p in path.parts) or video in seen:
            continue
        seen.add(video)
        target = first_label(row)
        if target is None or (args.conditional and target == "other"):
            continue
        games[path.parts[0]].append((video, target))
    rng = random.Random(args.seed)
    per_game, extra = divmod(args.samples, args.games)
    eligible = sorted(game for game, clips in games.items() if len(clips) >= per_game + bool(extra))
    if len(eligible) < args.games:
        raise ValueError(f"Only {len(eligible)} games contain enough eligible clips")
    selected_games = rng.sample(eligible, args.games)
    val_games = max(1, round(args.games * .20))
    test_games = max(1, round(args.games * .20))
    train_games = args.games - val_games - test_games
    splits = (["train"] * train_games + ["validation"] * val_games + ["test"] * test_games)
    sample = []
    for i, (game, split) in enumerate(zip(selected_games, splits)):
        for video, label in rng.sample(sorted(games[game]), per_game + (i < extra)):
            sample.append({"video": video, "game": game, "split": split, "label": label})
    return sample


def source_url(base, video):
    quoted = quote(video, safe="/")
    return base.replace("{video}", quoted) if "{video}" in base else base.rstrip("/") + "/" + quoted


def download(url, destination):
    digest = sha256()
    size = 0
    if url.startswith("file://"):
        path = Path(unquote(urlsplit(url).path))
        with path.open("rb") as source, destination.open("wb") as out:
            while chunk := source.read(256 * 1024):
                size += len(chunk)
                if size > MAX_BYTES:
                    raise ValueError("clip exceeds the 48 MiB download limit")
                digest.update(chunk)
                out.write(chunk)
    else:
        with requests.get(url, stream=True, timeout=(9, 38)) as response:
            response.raise_for_status()
            content_length = response.headers.get("Content-Length")
            if content_length and int(content_length) > MAX_BYTES:
                raise ValueError("clip exceeds the 48 MiB download limit")
            with destination.open("wb") as out:
                for chunk in response.iter_content(256 * 1024):
                    size += len(chunk)
                    if size > MAX_BYTES:
                        raise ValueError("clip exceeds the 48 MiB download limit")
                    digest.update(chunk)
                    out.write(chunk)
    return digest.hexdigest(), size


def read_prefix(path, prefix):
    # Schedule exclusively from the fixed window and nominal FPS. No clip duration,
    # frame count, filename, dimensions, camera ID or caption enters the model.
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("OpenCV could not decode the clip")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0 or fps > 240:
            raise ValueError("invalid source frame rate")
        target_times = np.arange(0.0, prefix-1e-8, 1.0 / FEATURE_HZ)
        wanted = np.floor(target_times * fps + 1e-7).astype(int)
        # The clip must contain an actual image for every distinct sample. Choosing
        # the last frame at or before each instant stays within the prefix.
        samples = {}
        interest = set(wanted.tolist())
        for index in range(int(wanted[-1]) + 1):
            if index not in interest:
                if not cap.grab():
                    raise ValueError("clip too short for the fixed prefix")
                continue
            ok, image = cap.read()
            if not ok:
                raise ValueError("clip too short for the fixed prefix")
            h, w = image.shape[:2]
            content = image[round(h * .18):round(h * .84), round(w * .06):round(w * .94)]
            if not content.size:
                raise ValueError("image too small")
            pixels = cv2.resize(content, GRID, interpolation=cv2.INTER_AREA)
            samples[index] = cv2.cvtColor(pixels, cv2.COLOR_BGR2YCrCb).astype(np.float32) / 255
        return np.stack([samples[index] for index in wanted])
    finally:
        cap.release()


def feature_vector(pixels):
    gray = pixels[:, :, :, 0]
    delta = np.diff(gray, axis=0)
    # The spatial grid describes layout; two motion summaries preserve when
    # movement happens. Chroma and gradient summaries retain coarse floor cues.
    mid = max(1, len(delta) // 2)
    early_motion = np.abs(delta[:mid]).mean(axis=0)
    late_motion = np.abs(delta[mid:] if mid < len(delta) else delta).mean(axis=0)
    mean_image = gray.mean(axis=0)
    gradient = np.hypot(cv2.Sobel(mean_image, cv2.CV_32F, 1, 0),
                        cv2.Sobel(mean_image, cv2.CV_32F, 0, 1))
    chroma = cv2.resize(pixels[:, :, :, 1:].mean(axis=0), (8, 5), interpolation=cv2.INTER_AREA)
    return np.concatenate([block.ravel() for block in
                           (mean_image, early_motion, late_motion, gray[-1]-gray[0], gradient, chroma)])


def feature_cache(row, args):
    url = source_url(args.video_base, row["video"])
    identity = f"{VERSION}|{cv2.__version__}|{args.prefix}|{url}"
    key = sha256(identity.encode()).hexdigest()
    output = args.cache / f"{key}.npz"
    if output.exists():
        try:
            with np.load(output, allow_pickle=False) as data:
                return data["features"], str(data["sha"]), int(data["size"]), True
        except (OSError, ValueError, KeyError):
            pass
    error = None
    for attempt in range(2):
        try:
            with tempfile.TemporaryDirectory(dir=args.cache, prefix="download-") as scratch:
                temporary = Path(scratch)
                media = temporary / "clip.mp4"
                digest, size = download(url, media)
                features = feature_vector(read_prefix(media, args.prefix))
                archive = temporary / "features.npz"
                np.savez_compressed(archive, features=features, sha=digest, size=size)
                os.replace(archive, output)
            return features, digest, size, False
        except requests.RequestException as exc:
            error = exc
    raise error


def split_summary(rows, labels):
    counts = Counter(row["label"] for row in rows)
    return {"clips": len(rows), "games": sorted({r["game"] for r in rows}),
            "labelCounts": {label: counts[label] for label in labels}}


def score(truth, pred, labels):
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, pred, labels=labels, zero_division=0)
    return {
        "accuracy": float(accuracy_score(truth, pred)),
        "macroF1": float(f1.mean()),
        "balancedAccuracy": float(recall[support > 0].mean()),
        "labelOrder": labels, "confusion": confusion_matrix(truth, pred, labels=labels).tolist(),
        "perLabel": {label: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(s)}
                     for label, p, r, f, s in zip(labels, precision, recall, f1, support)},
    }


def evaluate(rows, features, labels, seed):
    splits = {}
    for fold in ("train", "validation", "test"):
        selected = [row for row in rows if row["split"] == fold and row["video"] in features]
        if not selected:
            raise ValueError(f"No successfully decoded {fold} clips")
        x = np.stack([features[row["video"]] for row in selected])
        y = np.array([row["label"] for row in selected])
        splits[fold] = selected, x, y
    _, train, y_train = splits["train"]
    _, validation, y_val = splits["validation"]
    if set(y_train) != set(labels):
        raise ValueError(f"Training coverage lacks labels: {sorted(set(labels) - set(y_train))}")
    if len(train) < 8:
        raise ValueError("Too few training prefixes to fit PCA")
    components = min(32, len(train) - 1, train.shape[1])
    encoder = make_pipeline(StandardScaler(), PCA(n_components=components, svd_solver="randomized",
                                                  random_state=seed))
    encoded_train = encoder.fit_transform(train)
    encoded_validation = encoder.transform(validation)
    candidates = []
    for c in (0.03, 0.1, 0.3, 1.0, 3.0):
        model = LogisticRegression(C=c, max_iter=1500, class_weight="balanced", random_state=seed)
        model.fit(encoded_train, y_train)
        report = score(y_val, model.predict(encoded_validation), labels)
        candidates.append((report["macroF1"], -c, model))
    _, _, model = max(candidates, key=lambda item: item[:2])
    majority = sorted(Counter(y_train).items(), key=lambda item: (-item[1], item[0]))[0][0]
    results, outputs = {}, []
    for fold, (selected, x, truth) in splits.items():
        prob = model.predict_proba(encoder.transform(x))
        prediction = model.classes_[prob.argmax(axis=1)]
        results[fold] = {**split_summary(selected, labels), "model": score(truth, prediction, labels),
                         "majorityBaseline": score(truth, [majority] * len(truth), labels)}
        for row, predicted, spread in zip(selected, prediction, prob):
            outputs.append({**row, "prediction": str(predicted),
                            "probabilities": {str(k): float(v) for k, v in zip(model.classes_, spread)}})
    return {"pcaComponents": components, "validationSelectedC": model.C, "trainingMajority": str(majority),
            "splits": results, "predictions": outputs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captions", type=Path, required=True)
    parser.add_argument("--video-base", required=True, help="HTTPS base URL or template containing {video}")
    parser.add_argument("--cache", type=Path, required=True, help="Disk cache of features and content hashes, not raw videos")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--games", type=int, default=15)
    parser.add_argument("--samples", type=int, default=240)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--prefix", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--conditional", action="store_true", help="Restrict to clips whose first listed event is a shot")
    args = parser.parse_args()
    if not 1 <= args.workers <= 3:
        parser.error("--workers must be between 1 and 3")
    if not 6 <= args.games <= 40 or not args.games <= args.samples <= 2000:
        parser.error("Choose 6–40 games and at least one clip each, up to 2,000 clips")
    if not 0.3 <= args.prefix <= 2.0:
        parser.error("--prefix must be 0.3–2.0 seconds")
    if args.captions.resolve() == args.out.resolve():
        parser.error("--out must be separate from --captions")
    if not args.video_base.startswith(("https://", "file://")):
        parser.error("--video-base must use HTTPS or file:// for a local fixture")
    cv2.setNumThreads(1)
    args.cache.mkdir(parents=True, exist_ok=True)
    captions = args.captions.read_bytes()
    if not isinstance(data := json.loads(captions), list):
        parser.error("Expected a JSON array of BARD records")
    sample = build_sample(data, args)
    labels = ["2PT", "3PT"] if args.conditional else ["2PT", "3PT", "other"]
    provenance = {
        "pipeline": VERSION, "scriptSha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "captionsSha256": sha256(captions).hexdigest(),
        "sampleSha256": sha256(json.dumps(sample, sort_keys=True).encode()).hexdigest(),
        "seed": args.seed, "videoBase": args.video_base, "prefixSeconds": args.prefix,
        "featureHz": FEATURE_HZ, "versions": {"opencv": cv2.__version__, "numpy": np.__version__,
                                              "scikitLearn": sklearn.__version__},
    }
    output = {
        "status": "extracting", "provenance": provenance,
        "target": "First listed BARD caption event. 2PT/3PT regardless of make or miss, otherwise other.",
        "interpretation": "Clip-level classification, not a pre-release forecast. The first listed event may already be visible during the prefix or differ from temporal event order. No event timestamps are used. The fixed crop can retain broadcast or team cues. Nominal FPS is used to sample the fixed window, with approximately constant frame cadence assumed.",
        "conditionalOnFirstListedShot": args.conditional,
        "planned": {split: split_summary([r for r in sample if r["split"] == split], labels)
                    for split in ("train", "validation", "test")},
        "videos": [], "failures": [],
    }
    atomic_json(args.out, output)
    features, records, failures = {}, {}, {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        tasks = {pool.submit(feature_cache, row, args): row for row in sample}
        for i, task in enumerate(as_completed(tasks), 1):
            row = tasks[task]
            video = row["video"]
            try:
                vector, digest, size, cached = task.result()
                features[video] = vector
                records[video] = {**row, "sha256": digest, "bytes": size, "cacheHit": cached}
            except (OSError, ValueError, requests.RequestException, cv2.error) as exc:
                failures[video] = {**row, "error": str(exc)[:400]}
            if i % 10 == 0 or i == len(sample):
                print(f"{i}/{len(sample)} checked, {len(features)} eligible, {len(failures)} failed",
                      flush=True)
                output["videos"] = [records[row["video"]] for row in sample if row["video"] in records]
                output["failures"] = [failures[row["video"]] for row in sample if row["video"] in failures]
                atomic_json(args.out, output)
    try:
        output.update(evaluate(sample, features, labels, args.seed))
    except ValueError as exc:
        output.update(status="insufficient data", error=str(exc))
        atomic_json(args.out, output)
        parser.exit(1, f"{exc}\n")
    output["status"] = "done"
    atomic_json(args.out, output)
    print(f"Test macro F1 {output['splits']['test']['model']['macroF1']:.3f}; wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
