# READ next-action benchmark

READ forecasts the first of five tracked action categories beginning within **1.5 seconds** after a live half-court cutoff. The model uses the cutoff player's identity within the lineup and ten measured floor positions at the cutoff and about half a second earlier. It uses player IDs only for associating the same positions across frames. Jersey, identity, team name, ball height, shot clock and event information are absent from the feature vector.

The locked model scored **53.1% accuracy and 0.314 macro F1** over 8,899 candidate windows across two held-out games. Predicting `other` every time scored 61.0% accuracy and 0.151 macro F1. The hand-coded geometry baseline scored 44.5% accuracy and 0.212 macro F1.

## Protocol

Whole games are ordered by recorded date, then game ID. The earliest 60% rounded down are available for fitting and the later games stay held out. In this run, December 23 (0021500431) supplied 4,744 examples and both December 28 games (0021500465 and 0021500468) were held out in full. Model selection used the last quarter of the training game. In larger runs it uses the final training game. Optimizer inputs preserve chronological order. Validation selected the balanced linear model by macro F1 (0.268), compared with the natural-frequency linear model (0.216) and layered neural network (0.258). The selected model was refit on the training game only and its hash was printed before the held-out games were evaluated.

Candidate cutoffs are drawn from a uniform 0.40-second grid. The evaluation includes tracked live half-court sequences with the same ten players across the feature history and complete evaluation horizon. It requires an observed ball handler at the cutoff, or recent clear possession within the preceding 0.18 seconds. The labels use later tracking for scoring only. `other` means no proxy starts before the horizon. A missing future window is excluded and counted in the coverage report.

| Action | Definition used to label the tracking |
| --- | --- |
| Pass | Directed ball travel of at least 5.5 ft from stable possession to a teammate with stable possession. |
| Drive | The ball handler starts around 14–34 ft out and advances at least 7.7 ft toward the rim, reaching within 13.5 ft in at most 1.35 s. |
| Screen | A possible on-ball screen. A relatively stationary teammate comes close to the handler's path and trailing defender, with increasing handler separation afterward. |
| Shot | Rising ball trajectory that approaches the rim at plausible height, with an identifiable nearby player at the estimated release. |
| Other | No proxy starts after the cutoff and within 1.5 seconds. |

The labels are coordinate proxies. Screen labels measure the geometry of a possible on-ball screen. Foot position and ball trajectory alone leave some handoffs, blocks, screening technique and play calls unresolved. No independent film annotation or official action-play taxonomy was used for these five classes. The repeat cutoffs overlap, and the two game-level holdouts are insufficient to determine performance across arenas, video sources or eras.

## Held-out performance

| Action | Cutoffs | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Other | 5,425 | 67.4% | 70.1% | 0.687 |
| Pass | 2,195 | 34.8% | 23.6% | 0.281 |
| Drive | 357 | 13.5% | 9.8% | 0.114 |
| Possible screen | 149 | 8.1% | 24.2% | 0.121 |
| Shot | 773 | 31.6% | 43.5% | 0.366 |

At least one eligible cutoff preceded 702 passes, 128 drives, 47 possible screens, and 297 shots. The corresponding event-level recall was 37.3%, 18.0%, 57.4%, and 63.3%. Event-level recall counts whether any cutoff correctly called that upcoming event. Among windows with a positive action, correct-class rates were 31.1% at less than 0.5 s, 26.6% at 0.5–1.0 s, and 20.6% at 1.0–1.5 s. Each lead bin excludes `other`.

The two games supplied 8,899 scorable cutoffs. Roughly 27,423 additional grid times lacked a live tracked frame, 2,635 lacked a confident handler, 1,068 lacked a clear half-court orientation, 397 lacked observable future windows, and 58 lacked history. Counts by game, exact supports, training validation and the confusion matrix are in `metrics.json`. The 30 replay cases are a demonstration selection with three correct and three incorrect forecasts for each class, all drawn from the held-out Sacramento–Golden State game. Use the full cutoff report for accuracy.

## Use and reproduce

```sh
python3 -B read-repo/src/forecast.py train --tracking work/collected/tracking --out read-build/model
python3 -B read-repo/src/forecast.py predict --weights read-build/model/fitted.json --input read-build/film/ha-pass.input.json
```

CPU is the default. The supplied implementation needs NumPy, SciPy and PyTorch for fitting. Linear weight inference does not require PyTorch. The JSON weights contain feature scaling, ordered labels, the selected model's numerical weights and training game IDs. Local training caches can be removed and rebuilt from the raw tracks.

`schema.json` shows the replay format. Each replay contains a lineup and observed floor and ball coordinates in feet on a 94×50 floor. `t=0` is the cutoff. `clock` is seconds remaining in the period. The leading window is roughly four seconds and the trailing window is roughly four seconds. Small excursions beyond the painted court preserve the captured coordinates. Both false calls and correct calls are included.

The broadcast examples use independently marked floor positions at two cutoffs per game. The model forecast a pass (49.5%) and then a shot (60.3%) in the Harden–Allen sequence. It forecast a drive (37.1%) before the Jeff Green inbound and `other` (35.2%) before the James shot. These four example scores do not establish broadcast accuracy. A test that appended a future frame to each input left all four predictions unchanged.
