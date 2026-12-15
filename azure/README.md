# Train Possession Read on Azure ML

Use an existing Azure Machine Learning workspace, AmlCompute VM cluster, and versioned training environment. This path runs the same `src/forecast.py train` command as local training, on one cluster node. The job specification sets a 3,600-second runtime limit by default. The examples use a shorter limit for the three-game smoke run.

## Prepare the data

Run from the root of `read-repo`. The trainer needs a directory containing one complete raw SportVU JSON per game and the collector's `manifest.jsonl`. Submit at least three complete games. Start with three to check compatibility and runtime before collecting a larger sample.

```sh
# Existing files from this workspace, if available.
python3 tools/collect.py tracking \
  --cache ../work/collected/tracking --out azure/runs/tracking-smoke --offline

# Or collect 32 public archive games with a reproducible selection.
python3 tools/collect.py tracking --discover \
  --cache azure/runs/archive-cache --out azure/runs/tracking-32 \
  --from-date 2015-11-01 --to-date 2015-12-31 --limit 32 --seed 7
```

The archive route needs `bsdtar` from libarchive for .7z files. To fetch a fixed list, repeat `--archive <filename>.7z` instead of using discovery. The [SportVU archive](https://github.com/linouk23/NBA-Player-Movements) is publicly accessible. Confirm applicable tracking data permissions before sharing it or using a public datastore.

Keep the manifest with the full game files. The worker checks the game count, filenames, file sizes, and SHA-256 hashes. An existing versioned `uri_folder` data asset may provide the same layout. Preserve the exact game files or their immutable data asset and manifest for a rerun.

The trainer uses the first `floor(0.60 × N)` games chronologically for training and the rest for holdout. Three games exercise the one-game training and two-game holdout path. It selects between its linear and neural candidates on training-only validation, refits the winner, then evaluates the held-out games. The GPU option accelerates the neural candidate. Training uses seed 41, while the collector seed controls game selection. Repeat runs on the same environment and device for closer numerical comparability.

## Prepare the job

In an existing authenticated Azure CLI session with the `ml` v2 extension, set these variables from your workspace:

```sh
AZURE_SUBSCRIPTION='your-existing-subscription-id'
AZURE_RESOURCE_GROUP='your-existing-resource-group'
AZURE_WORKSPACE='your-existing-ml-workspace'
AZURE_COMPUTE='your-existing-training-cluster'
TRAINING_ENV='azureml:your-existing-training-environment:1'

az ml compute show --name "$AZURE_COMPUTE" \
  --resource-group "$AZURE_RESOURCE_GROUP" --workspace-name "$AZURE_WORKSPACE" \
  --subscription "$AZURE_SUBSCRIPTION" --query '{type:type,size:size,state:provisioning_state}' -o table
```

The pinned environment needs Python 3.9 or newer, NumPy, SciPy, and PyTorch. Use a compatible CUDA build of PyTorch and a GPU VM for `--device cuda`. With a CPU compute cluster, use `--device cpu`. See [Azure Container for PyTorch](https://learn.microsoft.com/en-us/azure/machine-learning/resource-azure-container-for-pytorch?view=azureml-api-2) for the curated environment bundle. Its explicit registry version can also be passed using `azureml://registries/azureml/environment/<name>/versions/<version>`. Select a version present in your registry and use that same version for repeat runs.

```sh
# This command only writes files locally. Use a new job directory for each preparation.
JOB_BUNDLE="azure/runs/possession-read-3"
python3 azure/job.py prepare \
  --job-dir "$JOB_BUNDLE" --compute "$AZURE_COMPUTE" \
  --environment "$TRAINING_ENV" --tracking azure/runs/tracking-smoke \
  --games 3 --device cuda --timeout 1800
```

For the 32-game run, use a new job directory, `--tracking azure/runs/tracking-32 --games 32 --timeout 3600`. Pass `--tracking azureml:your-sportvu-data:1` to use an existing data asset instead of a local directory. The spec references local data directly for Azure ML to stage on submission. The code snapshot includes the `src` Python modules and the worker, so reports, cached datasets, footage, and local configuration stay outside the code upload. Inspect the resulting `job.yml` and `code/source-manifest.json` before submission.

## Submit, monitor, and download

```sh
JOB_NAME="$(az ml job create --file "$JOB_BUNDLE/job.yml" \
  --subscription "$AZURE_SUBSCRIPTION" --resource-group "$AZURE_RESOURCE_GROUP" \
  --workspace-name "$AZURE_WORKSPACE" --query name --output tsv)"

az ml job stream --name "$JOB_NAME" \
  --subscription "$AZURE_SUBSCRIPTION" --resource-group "$AZURE_RESOURCE_GROUP" \
  --workspace-name "$AZURE_WORKSPACE"

az ml job download --name "$JOB_NAME" --output-name artifacts \
  --subscription "$AZURE_SUBSCRIPTION" --resource-group "$AZURE_RESOURCE_GROUP" \
  --workspace-name "$AZURE_WORKSPACE" --download-path azure/runs/results
```

After a successful run, the `artifacts` output includes `fitted.json`, `metrics.json`, `predictions.json`, `replays.json`, and `provenance.json`. Provenance records the exact games and source files by hash, the loaded package versions, and the execution device. To stop a job early, run `az ml job cancel --name "$JOB_NAME"` with the same workspace flags. Azure applies the configured limit once the job is running. Queuing and provisioning time can vary.

## Offline validation

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s azure -p 'test_job.py' -v
```

The tests cover the generated job spec, exact source snapshot, versioned asset references, mismatched data and counts, worker-to-trainer flags, artifact collection, and a missing-CUDA failure. The worker integration test uses a local trainer stub. With the real dataset and trainer dependencies installed, run the prepared worker on your machine for a complete smoke test:

```sh
python3 "$JOB_BUNDLE/code/azure/job.py" run \
  --tracking azure/runs/tracking-smoke --games 3 --device cpu \
  --out azure/runs/local-smoke-output
```

The CPU smoke run with games `0021500431`, `0021500465`, and `0021500468` produced all five artifacts, with 8,899 evaluated samples across two held-out games. Azure submission and GPU execution require the target workspace and cluster.

References: [Azure ML v2 command job specification](https://learn.microsoft.com/en-us/azure/machine-learning/reference-yaml-job-command?view=azureml-api-2), [Azure CLI job commands](https://learn.microsoft.com/en-us/cli/azure/ml/job), and [versioned training environments](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-manage-environments-v2?view=azureml-api-2).
