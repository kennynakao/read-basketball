"""Offline tests for the Azure job spec, source snapshot, data checks, and worker contract."""
from argparse import Namespace
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import job


class AzureJobTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)
        self.root = self.folder / "repo"
        (self.root / "azure").mkdir(parents=True)
        (self.root / "src").mkdir()
        shutil.copyfile(job.__file__, self.root / "azure" / "job.py")
        self.stub = self.root / job.FORECAST
        self.stub.write_text(
            "import argparse\nfrom pathlib import Path\n"
            "parser = argparse.ArgumentParser()\n"
            "parser.add_argument('operation', choices=['train'])\n"
            "parser.add_argument('--tracking', type=Path, required=True)\n"
            "parser.add_argument('--out', type=Path, required=True)\n"
            "parser.add_argument('--device', choices=['cpu', 'cuda'], required=True)\n"
            "args = parser.parse_args()\n"
            "assert len(list(args.tracking.glob('*.json'))) == 3\n"
            f"for output in {job.REQUIRED_ARTIFACTS!r}:\n"
            "    (args.out / output).write_text('{}')\n",
            encoding="utf-8",
        )
        (self.root / "private.txt").write_text("Do not copy", encoding="utf-8")
        self.tracking = self.folder / "tracking data"
        self.tracking.mkdir()
        records = []
        for game_id in ("0021500431", "0021500465", "0021500468"):
            item = self.tracking / f"{game_id}.json"
            item.write_text('{"events": []}', encoding="utf-8")
            records.append({
                "game_id": game_id,
                "relative_path": item.name,
                "sha256": job.file_digest(item),
                "size_bytes": item.stat().st_size,
            })
        (self.tracking / "manifest.jsonl").write_text(
            "\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8"
        )
        self.args = Namespace(
            compute="existing-training-cluster", environment="azureml:torch-scipy:5",
            games=3, device="cpu", timeout=1800, tracking=str(self.tracking), job_dir=self.folder / "job bundle",
        )

    def test_spec_and_exact_source_snapshot(self):
        result = job.prepare(self.args, self.root)
        spec = json.loads(result.read_text(encoding="utf-8"))
        self.assertEqual(spec["code"], "./code")
        self.assertEqual(spec["compute"], "azureml:existing-training-cluster")
        self.assertEqual(spec["environment"], "azureml:torch-scipy:5")
        self.assertEqual(spec["limits"], {"timeout": 1800})
        self.assertEqual(spec["resources"], {"instance_count": 1})
        self.assertEqual(spec["inputs"]["tracking"], {
            "type": "uri_folder", "path": str(self.tracking.resolve()), "mode": "download",
        })
        self.assertEqual(spec["inputs"]["games"], 3)
        self.assertEqual(spec["inputs"]["device"], "cpu")
        self.assertIn('"${{ inputs.tracking }}"', spec["command"])
        self.assertIn('"${{ outputs.artifacts }}"', spec["command"])
        snapshot = result.parent / "code"
        self.assertEqual(set(path.name for path in snapshot.iterdir()), {"azure", "src", "source-manifest.json"})
        sha256 = json.loads((snapshot / "source-manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(sha256["src/forecast.py"], job.file_digest(self.stub))
        with self.assertRaisesRegex(ValueError, "already exists"):
            job.prepare(self.args, self.root)

    def test_versioned_asset_path_is_preserved(self):
        self.args.tracking = "azureml:sportvu-2015-sample:7"
        self.args.environment = "azureml://registries/azureml/environment/acpt-pytorch-2.2-cuda12.1/versions/38"
        self.args.device = "cuda"
        spec = json.loads(job.prepare(self.args, self.root).read_text(encoding="utf-8"))
        self.assertEqual(spec["inputs"]["tracking"]["path"], self.args.tracking)
        self.assertEqual(spec["environment"], self.args.environment)
        self.assertEqual(spec["inputs"]["device"], "cuda")

    def test_mutable_asset_names_are_rejected(self):
        self.args.environment = "azureml:torch-scipy@latest"
        with self.assertRaisesRegex(ValueError, "explicitly versioned"):
            job.prepare(self.args, self.root)
        self.args.environment = "azureml:torch-scipy:5"
        self.args.tracking = "azureml:sportvu@latest"
        with self.assertRaisesRegex(ValueError, "explicit version"):
            job.prepare(self.args, self.root)

    def test_wrong_count_is_rejected(self):
        self.args.games = 4
        with self.assertRaisesRegex(ValueError, "Expected 4 games"):
            job.prepare(self.args, self.root)

    def test_extra_json_and_tampered_game_are_rejected(self):
        extra = self.tracking / "extra.json"
        extra.write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "do not match"):
            job.prepare(self.args, self.root)
        extra.unlink()
        (self.tracking / "0021500431.json").write_text('{"events": {}}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "SHA-256 or size mismatch"):
            job.prepare(self.args, self.root)

    def test_worker_passes_paths_and_persists_provenance(self):
        self.args.out = self.folder / "worker output"
        staged_root = job.prepare(self.args, self.root).parent / "code"
        fake_dependencies = {name: SimpleNamespace(__version__="test") for name in ("numpy", "scipy", "torch")}
        with patch.object(job, "ROOT", staged_root), patch.dict(sys.modules, fake_dependencies):
            job.run(self.args)
        provenance = json.loads((self.args.out / "provenance.json").read_text(encoding="utf-8"))
        self.assertEqual(provenance["game_count"], 3)
        self.assertEqual(provenance["device"], "cpu")
        self.assertEqual(provenance["games"][0]["game_id"], "0021500431")
        self.assertEqual(provenance["source_sha256"]["src/forecast.py"], job.file_digest(self.stub))
        self.assertEqual(
            sorted(path.name for path in self.args.out.iterdir()),
            sorted((*job.REQUIRED_ARTIFACTS, "provenance.json")),
        )

    def test_worker_fails_fast_without_requested_gpu(self):
        self.args.device = "cuda"
        fake_dependencies = {name: SimpleNamespace(__version__="test") for name in ("numpy", "scipy")}
        fake_dependencies["torch"] = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
        with patch.dict(sys.modules, fake_dependencies), self.assertRaisesRegex(RuntimeError, "CUDA was requested"):
            job.run(self.args)


if __name__ == "__main__":
    unittest.main()
