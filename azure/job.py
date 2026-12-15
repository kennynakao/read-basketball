"""Prepare a one-node Azure ML job locally, or run its SportVU training command."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "https://azuremlschemas.azureedge.net/latest/commandJob.schema.json"
FORECAST = Path("src/forecast.py")
REQUIRED_ARTIFACTS = ("fitted.json", "metrics.json", "predictions.json", "replays.json")


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_tracking_manifest(folder, expected_games):
    """Verify every game consumed by the trainer against the collector's manifest."""
    manifest = folder / "manifest.jsonl"
    records = {}
    with manifest.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            record = json.loads(line)
            game = record["game_id"]
            if not isinstance(game, str) or not re.fullmatch(r"[0-9]{10}", game):
                raise ValueError(f"Invalid game ID on manifest line {line_number}: {game!r}")
            name = f"{game}.json"
            if record["relative_path"] != name or name in records:
                raise ValueError(f"Wrong relative_path or duplicate game on manifest line {line_number}")
            records[name] = record

    if len(records) != expected_games:
        raise ValueError(f"Expected {expected_games} games, found {len(records)} manifest records.")
    observed = {entry.name for entry in folder.glob("*.json")}
    if observed != records.keys():
        raise ValueError("The tracking folder's JSON files do not match manifest.jsonl.")
    for name, record in sorted(records.items()):
        source_file = folder / name
        if not source_file.is_file() or source_file.is_symlink():
            raise ValueError(f"Expected a regular tracking JSON file: {name}")
        if source_file.stat().st_size != record["size_bytes"] or file_digest(source_file) != record["sha256"]:
            raise ValueError(f"Tracking SHA-256 or size mismatch: {name}")
    return [records[name] for name in sorted(records)]


def is_versioned_asset(value):
    return bool(re.fullmatch(r"azureml:[A-Za-z0-9_.-]+:[A-Za-z0-9_.-]+", value))


def is_versioned_environment(value):
    return is_versioned_asset(value) or bool(re.fullmatch(
        r"azureml://registries/[A-Za-z0-9_.-]+/environment(?:s)?/[A-Za-z0-9_.-]+/versions/[A-Za-z0-9_.-]+",
        value,
    ))


def make_spec(args, tracking_path):
    command = (
        'python azure/job.py run --tracking "${{ inputs.tracking }}" '
        '--games ${{ inputs.games }} --device ${{ inputs.device }} --out "${{ outputs.artifacts }}"'
    )
    return {
        "$schema": SCHEMA,
        "type": "command",
        "display_name": "SportVU Possession Read",
        "experiment_name": "sportvu-possession-read",
        "code": "./code",
        "command": command,
        "compute": f"azureml:{args.compute}",
        "environment": args.environment,
        "resources": {"instance_count": 1},
        "limits": {"timeout": args.timeout},
        "environment_variables": {"PYTHONUNBUFFERED": "1"},
        "inputs": {
            "tracking": {"type": "uri_folder", "path": tracking_path, "mode": "download"},
            "games": args.games,
            "device": args.device,
        },
        "outputs": {"artifacts": {"type": "uri_folder", "mode": "rw_mount"}},
    }


def prepare(args, root=ROOT):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*", args.compute):
        raise ValueError("--compute must be the name of an existing Azure ML compute cluster.")
    if not is_versioned_environment(args.environment):
        raise ValueError("--environment must reference an existing, explicitly versioned environment.")
    if not (root / FORECAST).is_file():
        raise ValueError(f"The trainer does not exist at {root / FORECAST}.")
    if args.tracking.startswith("azureml:"):
        if not is_versioned_asset(args.tracking):
            raise ValueError("Tracking data assets require an explicit version, azureml:<name>:<version>.")
        tracking_path = args.tracking
    else:
        folder = Path(args.tracking).resolve(strict=True)
        read_tracking_manifest(folder, args.games)
        tracking_path = str(folder)

    job_dir = args.job_dir.resolve()
    job_dir.parent.mkdir(parents=True, exist_ok=True)
    if job_dir.exists():
        raise ValueError(f"Job directory already exists: {job_dir}")
    with TemporaryDirectory(prefix=".possession-read-", dir=job_dir.parent) as temporary:
        stage = Path(temporary) / "job"
        relpaths = [Path("azure/job.py")]
        relpaths.extend(sorted(path.relative_to(root) for path in (root / "src").rglob("*.py")))
        manifest = {}
        for path in relpaths:
            origin = root / path
            if origin.is_symlink():
                raise ValueError(f"Source snapshots require a regular file: {origin}")
            destination = stage / "code" / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(origin, destination)
            manifest[path.as_posix()] = file_digest(destination)
        (stage / "code" / "source-manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        # JSON is valid YAML. The ML CLI parses this file just like its handwritten examples.
        (stage / "job.yml").write_text(
            json.dumps(make_spec(args, tracking_path), indent=2) + "\n", encoding="utf-8"
        )
        stage.rename(job_dir)
    return job_dir / "job.yml"


def run(args):
    import numpy
    import scipy
    import torch

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in the selected Azure environment and VM.")
    folder = Path(args.tracking).resolve(strict=True)
    records = read_tracking_manifest(folder, args.games)
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    source_manifest = ROOT / "source-manifest.json"
    source_hashes = json.loads(source_manifest.read_text(encoding="utf-8"))
    for filename, expected_hash in source_hashes.items():
        if file_digest(ROOT / filename) != expected_hash:
            raise ValueError(f"Code snapshot SHA-256 mismatch: {filename}")
    provenance = {
        "game_count": args.games,
        "games": [{key: game[key] for key in ("game_id", "relative_path", "size_bytes", "sha256")} for game in records],
        "tracking_manifest_sha256": file_digest(folder / "manifest.jsonl"),
        "source_sha256": source_hashes,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "device": args.device,
        "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
        "azure_run_id": os.getenv("AZUREML_RUN_ID"),
    }
    print(f"Verified {args.games} SportVU games. Running the repository trainer on {args.device}.", flush=True)
    subprocess.run(
        [
            sys.executable, str(ROOT / FORECAST), "train",
            "--tracking", str(folder), "--out", str(output), "--device", args.device,
        ],
        cwd=ROOT,
        check=True,
    )
    missing = [name for name in REQUIRED_ARTIFACTS if not (output / name).is_file()]
    if missing:
        raise RuntimeError(f"Trainer exited without required artifacts: {', '.join(missing)}")
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


def min_int(minimum):
    def parse(value):
        try:
            result = int(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"Enter an integer greater than or equal to {minimum}.") from exc
        if result < minimum:
            raise argparse.ArgumentTypeError(f"Enter an integer greater than or equal to {minimum}.")
        return result
    return parse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    configure = commands.add_parser("prepare", help="Prepare a job specification and code snapshot without Azure calls.")
    configure.add_argument("--job-dir", type=Path, required=True)
    configure.add_argument("--compute", required=True)
    configure.add_argument("--environment", required=True)
    configure.add_argument("--timeout", type=min_int(1), default=3600, help="Maximum Azure job runtime in seconds.")
    worker = commands.add_parser("run", help="Run the trainer in an environment using a prepared snapshot.")
    worker.add_argument("--out", type=Path, required=True)
    for command in (configure, worker):
        command.add_argument("--tracking", required=True)
        command.add_argument("--games", type=min_int(3), required=True)
        command.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    try:
        if args.operation == "prepare":
            print(prepare(args))
        else:
            run(args)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
