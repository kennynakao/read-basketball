# READ Basketball · v2.1

Open [the film room](https://kennynakao.github.io/read-basketball/) or run the bundled index.html locally to freeze a possession, see the forecast, then reveal how it unfolded. Switch models to re-score the same selected December examples, review misses or test your own tracking. Everything runs locally in a modern browser.

**READ predicts the first tracked action in the next 1.5 seconds.** It chooses pass, drive, possible screen, shot or Other. The Azure Cloud Shell run used CPU training. The motion model uses up to 2.4 seconds of movement, ball height and speed, defender pressure, possession history and clock context. The two-snapshot variant supports reviewed film with much less tracking information.

## Latest test on seven games, January 14–15, 2016

The demo opens in **Early calls** mode. Before a labeled action began, how often could READ already identify it? With at least 0.45 seconds of lead time, the new mode got **2,822 of 8,054** such windows right. The original got 2,612 right. The new mode improved early recall on all seven games compared with the original. The separate **Overall accuracy** mode made fewer false calls, but missed more developing plays.

| Model | Overall accuracy | Early action recall | Macro F1 | Correct named calls |
| --- | ---: | ---: | ---: | ---: |
| **Early calls** | 65.62% | 35.04% | 0.445 | 5,063 / 10,633 (47.62%) |
| Overall accuracy | 66.18% | 30.06% | 0.430 | 4,441 / 8,922 (49.78%) |
| First retrain · motion | 64.86% | 34.02% | 0.433 | 4,888 / 10,453 (46.76%) |
| Two snapshots | 63.48% | 31.77% | 0.417 | 4,488 / 10,165 (44.15%) |
| First retrain · snapshots | 62.56% | 33.80% | 0.412 | 4,733 / 11,021 (42.95%) |
| Original | 57.66% | 32.43% | 0.380 | 4,510 / 13,412 (33.63%) |
| Always Other | 62.03% | 0.00% | 0.153 | No calls |

The test used 32,458 overlapping cutoffs, spaced 0.4 seconds apart when eligible. These are repeated opportunities within possessions. Early action recall only counts windows with a pass, drive, possible screen or shot 0.45 to 1.5 seconds ahead. Overall accuracy also counts Other, which accounts for 62.03% of all windows. A drive was the hardest action for Early calls, with only 121 of 1,414 identified at any lead time. Neither mode achieved 95%.

Eight later games were reserved for this experiment. Atlanta at Milwaukee (0021500599) yielded zero eligible windows. We kept it in the manifest and did not substitute another game. See the [per-game scores](reports/early.json), [full predictions](reports/early-log.csv.gz), [selection manifest](reports/early-games.json) and [validation settings](reports/early-settings.json).

## Earlier hybrid test on January 13, 28,470 windows

These six games were set aside for the second experiment. The Overall accuracy mode combines the first retrain with decision trees. Validation games determined the blend and class adjustments. The earlier two test sets were already scored before this experiment.

| Model | Accuracy | Macro F1 | Pass precision | Pass recall | Correct named calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| **v2.1 motion** | 65.26% | 0.421 | 54.04% | 37.06% | 3,890 / 7,928 (49.1%) |
| v2.1 two snapshots | 62.28% | 0.406 | 47.23% | 37.92% | 3,876 / 8,999 (43.1%) |
| First retrain · motion | 63.83% | 0.420 | 50.02% | 41.72% | 4,244 / 9,223 (46.0%) |
| First retrain · snapshots | 61.08% | 0.394 | 44.44% | 40.89% | 4,055 / 9,773 (41.5%) |
| Original | 56.79% | 0.375 | 46.65% | 28.62% | 3,903 / 11,734 (33.3%) |
| Always Other | 61.60% | 0.152 | — | 0.00% | None |

The motion model’s change from the original was **+8.47 percentage points**, with higher accuracy on 6 of 6 games. The paired game bootstrap interval was +7.85 to +9.09 points.

Compared with the first motion retrain, the change was +1.43 points (paired bootstrap interval +1.23 to +1.63).

## Same 12 games, 53,535 windows

| Model | Accuracy | Macro F1 | Pass precision | Pass recall | Correct named calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| **v2.1 motion** | 65.91% | 0.430 | 53.03% | 39.52% | 7,588 / 15,364 (49.4%) |
| v2.1 two snapshots | 63.24% | 0.421 | 47.58% | 41.27% | 7,769 / 17,604 (44.1%) |
| First retrain · motion | 64.59% | 0.431 | 49.53% | 44.73% | 8,341 / 17,878 (46.7%) |
| First retrain · snapshots | 62.06% | 0.411 | 44.97% | 44.83% | 8,179 / 19,166 (42.7%) |
| Original | 57.45% | 0.386 | 45.97% | 30.68% | 7,858 / 22,906 (34.3%) |
| Always Other | 61.86% | 0.153 | — | 0.00% | None |

The motion model’s change from the original was **+8.46 percentage points**, with higher accuracy on 12 of 12 games. The paired game bootstrap interval was +7.91 to +9.01 points.

Compared with the first motion retrain, the change was +1.32 points (paired bootstrap interval +1.08 to +1.53).

## January 12 comparison, 26,111 windows

| Model | Accuracy | Macro F1 | Pass precision | Pass recall | Correct named calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| **v2.1 motion** | 66.43% | 0.435 | 52.56% | 37.28% | 3,557 / 7,062 (50.4%) |
| v2.1 two snapshots | 63.66% | 0.415 | 47.25% | 38.61% | 3,572 / 8,050 (44.4%) |
| First retrain · motion | 64.94% | 0.434 | 48.52% | 42.17% | 3,910 / 8,336 (46.9%) |
| First retrain · snapshots | 63.00% | 0.411 | 45.50% | 42.49% | 3,805 / 8,755 (43.5%) |
| Original | 58.00% | 0.381 | 46.14% | 29.44% | 3,710 / 10,835 (34.2%) |
| Always Other | 62.20% | 0.153 | — | 0.00% | None |

The motion model’s change from the original was **+8.43 percentage points**, with higher accuracy on 6 of 6 games. The paired game bootstrap interval was +7.65 to +9.38 points.

Compared with the first motion retrain, the change was +1.49 points (paired bootstrap interval +0.98 to +1.94).

These scores measure overlapping prediction windows against rules derived from SportVU movement. They do not establish recognition of a coach’s named play or automatic performance on raw video. See the [method, per-action results and limits](reports/V2.md), [earlier predictions](reports/hybrid-log.csv.gz), [comparison on seven film examples](reports/v2-film.json) and [recorded test inputs](reports/hybrid-checks.json).

## Run a forecast

The motion command below runs Early calls. Omit `--early-settings reports/early-settings.json` to select Overall accuracy. In the browser, select the same mode before loading a motion snapshot. The two-frame film model matched 3 of 7 reviewed examples, including 1 of the 3 examples in the earlier landscape video. The full motion model cannot run on those two-frame examples.

For packaged inference, install NumPy and SciPy. For new training and data collection, use the full requirements. The pilot archive collector uses bsdtar from libarchive. The motion example uses the December 23 pilot game. The cutoff is measured in seconds since the first recorded frame. The exported snapshot contains only inputs and can be opened with **Test your own tracking**.

~~~sh
python -m pip install numpy scipy
python src/forecast.py predict --weights reports/hybrid-position.json --input examples/film/landscape-24.input.json
python tools/check_film.py
python tools/collect.py tracking --archive 12.23.2015.SAS.at.MIN.7z --out data/tracking
python src/predict_motion.py --game data/tracking/0021500431.json --cutoff 0.8 --weights reports/hybrid-motion.json --early-settings reports/early-settings.json --export snapshot.json
~~~

To retrain, see [reproduction instructions](reports/V2.md#reproduce). To rebuild the offline site, run the commands below.

~~~sh
python tools/build_web.py --out index.html --video READ-Azure.mp4
node tests/browser_smoke.cjs
python -m unittest discover -s tests
node tests/verify_v2.cjs
node tests/verify_site.cjs
~~~

## Earlier work

The [original public project](https://github.com/kennynakao/read-basketball) includes separate team-pattern and video experiments. The bundled video is the earlier demonstration. The [old reports](reports/README.md) preserve their original model definitions, weights, inputs and results.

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

The tests check weight hashes, recompute results from the logs, verify splits and compare 156 bundled replays with their archived outputs. The browser uses frozen pre-cutoff features for motion replays and two snapshots for earlier models. The log and outcome display use the rest of each example after the prediction is made.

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
