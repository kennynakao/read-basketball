# Earlier READ experiments on Azure

For the new action model and the updated comparisons, see the [v2 model report](V2.md).

The reported runs used Python 3.12 on an ephemeral Azure Cloud Shell CPU session. The optional Azure ML job template is a separate path. No dedicated VM or GPU was required for the reported runs. Raw games and broadcast clips are excluded.

## Forecasting from tracking

The [manifest](games.txt) records each archive name, game filename and original Git blob hash. The initial sample took every sixth eligible 2015 archive through Dec 22, up to 54 games, and every seventh January archive up to 12. Two of 66 games, 0021500065 and 0021500237, yielded zero eligible on-ball windows and were excluded. The tactical run used a fixed subset selected separately, listed in its report. No December 28 pilot replays occur in either training set.

| Task | Earlier games | Refit windows | Later games | Test windows | Accuracy | Always other | Macro F1 | Baseline F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Team pattern | 14 | 31,558 | 4 | 9,225 | 82.97% | 91.48% | .262 | .159 |
| On-ball action | 52 | 237,307 | 12 | 53,535 | 57.45% | 61.86% | .386 | .153 |

The tasks share some games and have different labels and sampling intervals. Do not pool the rows. A cutoff is an overlapping opportunity to predict, so counts exceed the number of distinct plays. Selection requires complete coverage for the scoring horizon. Positions, teams and handler at the cutoff plus earlier positions determine every model input. Numeric proxies for later events supply the evaluation labels. No coach playbook information was available. These experiments do not establish recognition of a coach's play call or intended receiver.

**Team patterns.** We compared linear, class-weighted linear and class-weighted nonlinear models using the last training game for validation. The nonlinear model won on macro F1. The final model refit all 14 earlier games. The frozen model scored cutoffs every 0.8 seconds on four later games. Of 1,197 calls naming a pattern, 186 were correct (15.54%). It caught 186 of 786 windows containing a named pattern (23.66%). For possible screens, 91 of 344 screen calls matched, while 82 of 119 eligible screen events were flagged at least once. These are different denominators. Give-and-go had zero correct calls. See [label rules](../docs/patterns.md), [model](tactic-weights.json), [metrics](tactic.json), [all forecasts](tactic-predictions.jsonl.gz), [event coverage](tactic-events.jsonl.gz) and [selected replays](tactic-replays.json).

**On-ball actions.** We fitted to the first 44 games, selected on the next 8, then refitted on all 52 earlier games. The neural network won on macro F1 over two logistic regressions. The 12 January games were scored every 0.4 seconds after freezing the fit. The model got 7,858 of 22,906 named calls right (34.31%). See the [model](cloud-weights.json), [metrics and game IDs](cloud.json) and [complete test CSV](cloud-log.csv.gz). Its demo gallery re-scores the 30 pilot examples, which are separate from January evaluation.

The 95% accuracy goal remains unmet. Both models beat the majority baseline on macro F1 and trail it on raw accuracy. Future work should prioritize manually verified onset times, richer multi-second histories, a checked broadcast-to-tracking test set, and evaluation on fresh games. Repeatedly tuning against these test games would invalidate them as a blind benchmark.

### Rebuild from the repository root

Use a fresh output directory each time inputs or feature logic change. With Python dependencies and libarchive's bsdtar installed, allow about 8 GB of space. The restore script verifies each archive against the saved manifest and creates a smaller directory of symlinks for patterns. Use a platform with symlink support.

~~~sh
python tools/restore_games.py --dry-run
python tools/restore_games.py
python src/train_azure.py --tracking data/azure/actions --out runs/actions --test-start 2016-01-01
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python src/patterns.py train \
  --tracking data/azure/patterns --cache runs/cache --holdout 4 --out runs/patterns --step 0.8
~~~

The archived model files are the exact weights used for scoring. Training on different numeric libraries or hardware can produce slightly different outputs.

## Separate broadcast experiment

The [BARD experiment](video.json) sampled 288 distinct clips from 18 games. Training used 160 clips from ten games. Validation and testing each used 64 clips from four different games. A fixed 0.8-second prefix at 10 Hz supplies spatial and motion features. A training-only scaler and 32-component PCA feed balanced logistic regression. Five regularization choices were ranked on validation macro F1. The target is the first listed two-point shot, three-point shot or other event in the caption. BARD captions can describe an action already visible, so the 26/64 result (40.63%, macro F1 .389) cannot establish early prediction. Always calling the training majority got 29/64 (45.31%, macro F1 .208). This auxiliary classifier was evaluated separately. Its output does not train the court models.

~~~sh
python tools/collect.py videos --bard --out data/film
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python src/video_pretrain.py \
  --captions data/film/bard-captions.json \
  --video-base https://huggingface.co/datasets/GabrieleGiudici/BARD/resolve/37196c0f28f72c14c2923768eaaac1f9eee0515e \
  --games 18 --samples 288 --cache runs/features --out runs/video.json --workers 3
~~~

The report contains clip paths, hashes, split membership, versions, scores and predictions. Re-download only material you are authorized to use. For source credits see the [data guide](../docs/DATA.md).
