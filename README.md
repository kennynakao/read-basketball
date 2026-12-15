# READ Basketball

[Open the interactive demo](https://kennynakao.github.io/read-basketball/) · [Watch the 25-second cut](https://kennynakao.github.io/read-basketball/READ-Azure.mp4) · [Audit the results](reports/README.md)

READ freezes a possession and scores what might happen in the next 1.5 seconds. Reveal the rest of the play to compare the forecast with what the tracking recorded. The browser runs inference over the bundled weights and court coordinates.

- **Next action** scores pass, drive, possible on-ball screen, shot, and other.
- **Team patterns** scores handoff, possible screen, give-and-go, kick-out, reversal, and other.
- **Broadcast review** includes four forecast cutoffs from two Cleveland possessions. The inputs use reviewed player identities and court coordinates. The [vision tools](vision/README.md) can propose tracks for review on other clips.

Both tracking models use the known ball handler at the cutoff and the floor positions of all ten players at the cutoff and approximately half a second earlier. Future tracking establishes evaluation labels. The models use approximate movement labels, and their class scores are uncalibrated. Use the replay to inspect the evidence for a read, particularly when identifying a screen or a multi-pass pattern.

## Results from Azure

**The 95% target was not reached.** Of 1,197 times the team model named a pattern, 186 calls matched the tracking label. The opening replay shows a kick-out from Harrison Barnes to Andre Iguodala that the model called 0.68 seconds before the pass. Browse plays and filter for misses to see where the same method breaks down.

| Forecast | Test games | Windows | Accuracy | Always other | Macro F1 | Baseline F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Team pattern | 4 | 9,225 | 82.97% | 91.48% | .262 | .159 |
| On-ball action | 12 | 53,535 | 57.45% | 61.86% | .386 | .153 |

The two models miss many real actions. Both have higher macro F1 and lower overall accuracy than the majority baseline. In a separate experiment, a classifier trained from the opening frames of BARD videos scored 26/64 on unseen clips. The captions lack exact event times, so that result measures clip classification.

The expanded runs used Azure Cloud Shell CPUs. Of 66 SportVU archives, 64 had usable on-ball windows. [Full training commands and logs](reports/README.md) cover the game splits, proxy labels and evaluation. An optional [Azure ML job template](azure/README.md) is included for managed compute.

## Quickstart

From the repository root, create a Python 3.10+ environment and install the dependencies.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python src/forecast.py predict \
  --weights reports/cloud-weights.json \
  --input examples/film/ha-pass.input.json

python src/patterns.py predict \
  --model reports/tactic-weights.json \
  --input examples/film/ha-pass.input.json
```

The example predictions use bundled weights and require no game downloads. On Windows, activate the environment with `.venv\Scripts\Activate.ps1` from PowerShell. For prediction alone, install NumPy and SciPy instead of the full requirements.

Build the demo from the bundled examples and serve it locally.

```sh
python tools/build_web.py --out index.html --video READ-Azure.mp4
python -m http.server 8000
```

Open `http://localhost:8000/`. Run `node tests/predict_parity.cjs` with Node.js 18+ to check Python and browser score parity and verify that appended future frames leave forecasts unchanged.

## Earlier pilot evaluation

The two pilot models were fitted on Spurs–Timberwolves on December 23, 2015, and evaluated on two complete held-out games on December 28. The 8,899 eligible cutoffs overlap within those games.

| Task | Model accuracy | Always-other accuracy | Model macro F1 | Always-other macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Next action | 53.1% | 61.0% | 0.314 | 0.151 |
| Team patterns | 78.6% | 91.3% | 0.218 | 0.159 |

The models had higher macro F1 and lower overall accuracy than the majority baseline. Named patterns are infrequent and individual calls can be unreliable. The browser shows selected clips. The full local results and label definitions are in the [next-action benchmark](examples/model/README.md) and [pattern benchmark](docs/patterns.md).

## Verify the release

~~~sh
python -m unittest discover -s tests
python -m unittest discover -s vision
python -m unittest discover -s azure
node tests/predict_parity.cjs
node tests/verify_site.cjs
~~~

The tests check weight hashes, recompute results from the logs, verify splits and compare 156 bundled replays with their archived outputs. The browser runs the frozen weights over two snapshots, excluding future coordinates and outcome labels. The log and outcome display use the rest of each example after the prediction is made.

## Reproduce pilot tracking training

Install `bsdtar` from libarchive to extract the archived games. If you already have unpacked SportVU JSON, see the [offline collection instructions](docs/DATA.md).

```sh
python tools/collect.py tracking \
  --archive 12.23.2015.SAS.at.MIN.7z \
  --archive 12.28.2015.MIN.at.SAS.7z \
  --archive 12.28.2015.SAC.at.GSW.7z \
  --out data/tracking

python src/forecast.py train --tracking data/tracking --out runs/action
python src/patterns.py train --tracking data/tracking --holdout 2 --out runs/patterns
```

The [data guide](docs/DATA.md) covers provenance, SHA-256 manifests, larger seeded collections, and chronological splitting. With a larger tracking cache, `src/train_azure.py --help` lists the Cloud Shell runner's date-based holdout and worker options.

## Video workflows

- [Film example inputs](examples/film/README.md) contain cutoff geometry for the two reviewed possessions. [Vision setup](vision/README.md) explains how to mark court landmarks, track players with a local YOLOv8n ONNX model, and review uncertain identities before export.
- [Video rendering](media/README.md) builds original court animations and, with authorized source clips, the broadcast edition. The render workflow uses FFmpeg.
- [BARD](https://huggingface.co/datasets/GabrieleGiudici/BARD) supplies a separate broadcast-video experiment in `src/video_pretrain.py`. It measures video-prefix classification against BARD labels. Its results do not measure the coordinate models' performance. The [data guide](docs/DATA.md) documents caption collection and source terms.

The repository includes source, model weights, metrics and selected numeric replay data. Obtain raw tracking and any broadcast clips through their respective sources.
