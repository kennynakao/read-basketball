# Team movement pattern forecast

The forecast scores the first detected pattern by the team in control in the next 1.5 seconds. It uses the current handler and the positions of all ten players now and 0.50–0.65 seconds earlier. The input has no identities, game clocks, ball flight, event annotations, or frames after the cutoff. A call is a model score against tracking proxies. The scores have class weights and have not been calibrated as probabilities.

| Label | Tracking evidence |
| --- | --- |
| Handoff | Adjacent stable same-team ball-control stints with players within 3.85 ft during the exchange, ball travel of at most 6.4 ft, ball height of at most 7.5 ft, and at least one player moving beforehand. Short passes can look the same. |
| Possible screen | The handler moves past a relatively stationary teammate near the closest defender, who falls farther behind. Player trajectories cannot establish contact, intent, or the defensive assignment. |
| Give-and-go | The first of two connected teammate passes. The original sender receives the return after moving at least 4 ft toward the rim. The second release occurs 0.34–3.10 seconds after the first. |
| Kick-out | A teammate pass traveling at least 11 ft from a sender at most 14 ft from the rim to a catcher at least 20 ft from it, taking the ball at least 7 ft farther out. |
| Reversal | One pass or two connected passes move between opposite wing bands and at least 18 ft across the court. The second release on a two-pass sequence occurs within 2.35 seconds. |
| Other | No named proxy starts in the forecast horizon. This includes many ordinary passes, drives, shots, and possessions that have no immediate exchange. |

A pass must connect consecutive stable control stints and follow a low directed flight toward the catcher. Pass patterns are timed at the estimated release. Later tracking can confirm a label after the 1.5-second window, especially for give-and-go and the two-pass reversal. That confirmation does not enter the forecast features. The earliest onset wins, and an equal-frame tie takes give-and-go, kick-out, reversal, handoff, then screen in that order. Compound and standalone proxies can overlap. There is no human tactical annotation for these games.

The data reader sorts actual SportVU game archives in chronological order, streams one game at a time, and can reuse normalized per-game caches. The scoring grid runs every 0.40 seconds. Eligible cutoffs require live play, known ball control, stable 5-on-5 geometry in a clear half court, available history, and a continuous tracking segment through the scoring horizon. Across the two held-out games there were 8,899 eligible cutoffs. A further 367 cutoffs with usable histories and half-court geometry were censored for incomplete future coverage.

## Local benchmark

Game 0021500431 on December 23 supplied all fitting data. Its fourth quarter formed the validation block and selected a class-weighted nonlinear logistic model with fixed nonlinear features. Candidate six-class macro F1 scores were .191 for linear, .243 for class-weighted linear, and .255 for class-weighted nonlinear. The selected model was refit on the full training game, serialized and hashed before decoding either December 28 holdout game. The holdout contains consecutive and overlapping cutoffs from two games. Results are descriptive and cannot establish performance across NBA seasons, teams, or broadcast camera feeds.

| Evaluation | Cutoffs | Accuracy | Macro F1 | Named-class macro F1 |
| --- | ---: | ---: | ---: | ---: |
| MIN–SAS 0021500465 | 4,137 | 77.3% | .213 | .082 |
| SAC–GSW 0021500468 | 4,762 | 79.8% | .221 | .087 |
| Pooled model | 8,899 | 78.6% | .218 | .085 |
| Pooled always-other baseline | 8,899 | 91.3% | .159 | .000 |

| Named class | Correct / actual cutoffs | Correct / model calls | Events called at least once / eligible events |
| --- | ---: | ---: | ---: |
| Handoff | 5 / 83 | 5 / 109 | 4 / 27 |
| Possible screen | 28 / 148 | 28 / 380 | 20 / 47 |
| Give-and-go | 0 / 20 | 0 / 0 | 0 / 6 |
| Kick-out | 59 / 233 | 59 / 568 | 33 / 70 |
| Reversal | 41 / 292 | 41 / 394 | 22 / 92 |

One proxy give-and-go occurred in the training game. Across all named patterns, only 133 of 1,451 calls matched the named label. The model has higher macro F1 than the majority baseline and lower accuracy. Treat named calls as low-reliability suggestions. Event-level results ask whether any eligible cutoff predicted the event, whereas cutoff-level rows score every separate call. The showcase ranks examples by confidence within game, truth class, and hit/miss stratum. It was selected for review and does not represent class frequency.

## Reproduction

From the workspace root with Python, NumPy, and SciPy available:

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python3 -B read-repo/src/patterns.py train \
  --tracking work/collected/tracking --cache read-build/model/cache \
  --holdout 2 --out read-build/patterns
python3 -B -m unittest discover -s read-repo/tests -p 'test_patterns.py'
python3 -B read-repo/src/patterns.py predict \
  --model read-build/patterns/fitted.json --input input.json
```

Set the holdout count so its first game is on a later date than the final training game. With multiple training games the final training game is the validation block. The reader retains feature rows from training games and loads held-out games one at a time. The frozen fit is stored as model layers in JSON. A 60-game training run and its maximum memory use have not been measured.

Files in the output directory:

- `metrics.json` records training-only model selection, coverage, the baseline, class precision and recall, confusion matrices, and the frozen weights hash.
- `predictions.jsonl` records every eligible held-out cutoff, observed label, forecast, class scores, and the lead time and index of the matched event when present.
- `events.jsonl` records every held-out named proxy, timing, player IDs, evidence, eligibility, and how often it was called correctly.
- `replays.json` has 44 court clips, 22 from each held-out game. Each includes 10 tracked players, the tracked ball, forecast cutoff, exact inference history, truth, class scores, and when available the evidence behind the resulting proxy. The 44 displayed forecasts were replayed through the public inference function and matched logged scores to within (4 × 10^{-16}).

Inference accepts one replay object or the same input form as the original next-action forecast. Coordinates are 94×50-foot court positions. Use consistent player IDs and team assignments. Frames use relative seconds, default cutoff 0, and a known handler at the cutoff. Frame coordinates can be ordered arrays with a top-level `players` roster, or keyed by ID with `offense` and `defense` lists of five each.
