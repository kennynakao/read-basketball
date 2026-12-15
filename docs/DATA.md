# Basketball data

The collector uses Python 3.9+ and the standard library. Extracting a SportVU `.7z` archive also requires `bsdtar` from libarchive. Run commands from the repository root. Keep tracking payloads, archive caches, captions and film in local or otherwise authorized storage.

## NBA SportVU tracking

The source is the public 2015–16 archive mirrored by [BasketballData](https://github.com/neilmj/BasketballData) and [NBA Player Movements](https://github.com/linouk23/NBA-Player-Movements). These are archived Stats Perform SportVU logs, with nominally 25 samples per second, ten players in court coordinates and the ball including height. Archive coverage is incomplete. Raw moments can repeat across events, and gaps and clock misalignment occur. The repos expose downloads but do not establish redistribution rights for the original tracking data.

Select a reproducible batch with a date range, size and seed. `--discover` fetches and caches the public GitHub archive index. With no seed, selection begins with the earliest available date. The seed only affects selection, while the manifest always sorts by game date and ID.

```bash
python3 tools/collect.py tracking --discover \
  --cache data/archive-cache --out data/tracking \
  --from-date 2015-11-01 --to-date 2015-12-31 --limit 32 --seed 7
```

Repeat `--archive` to select exact archive filenames and reuse a downloaded cache. Repeat `--game` to select game IDs from unpacked inputs. `--offline` uses only local input files. `--offline --discover` reads a previously cached Git tree index.

```bash
python3 tools/collect.py tracking --offline --cache /path/to/local/archives \
  --out data/tracking \
  --archive 12.23.2015.SAS.at.MIN.7z \
  --archive 12.28.2015.MIN.at.SAS.7z \
  --archive 12.28.2015.SAC.at.GSW.7z

python3 tools/collect.py tracking --offline \
  --cache /path/to/unpacked/tracking --out data/tracking
```

Each file preserves upstream JSON and is named `<game_id>.json`. Its manifest row gives the game ID, date, away and home team abbreviations, relative path, byte count and SHA-256. Archive rows also record the archive name, URL and hash when collected from the archive. For earlier locally unpacked inputs, unverified archive fields are null. SHA-256 pins cover the three development archives. Other archives are fingerprinted on collection. For a repeatable remote run, retain the Git tree index, archive filenames and manifest hashes. Archive collection uses bounded download and extraction, and reruns reuse matching inputs. Compressed samples from the development set are 5–7 MB each and their unpacked files are about 90–112 MiB, so allow roughly 4 GB for a 32-game run.

The three development games are Spurs at Timberwolves (`0021500431`, Dec. 23, 2015), Timberwolves at Spurs (`0021500465`, Dec. 28), and Kings at Warriors (`0021500468`, Dec. 28). Deduplicate moments within game before building examples, retain gaps as gaps, and use official play-by-play to validate event times against the trajectories.

## Film and annotations

`videos` creates a link and annotation manifest. By default it includes five NBA film study clips of the Bucks' staggered ball screen and the Suns' Spain pick-and-roll. Annotations describe the set and its outcome at clip level. They do not locate the instant of the action or label the individual frames. The collector keeps broadcast media as links. [NBA film study](https://www.nba.com/news/film-study-key-plays-actions-2022-playoffs).

```bash
python3 tools/collect.py videos --offline --out data/film
python3 tools/collect.py videos --bard --nba-games --out data/film
```

| Source | What it offers | How to use it |
| --- | --- | --- |
| [BARD](https://huggingface.co/datasets/GabrieleGiudici/BARD) and [paper and code](https://github.com/GabrieleGiudic/BARD) | The authors report 14,676 consolidated clips from 60 NBA games in 2024–25. Labels cover play-by-play events, jersey numbers and team colors. The video release also contains raw clips. | `--bard` retrieves the authors' pinned caption JSON (44 MB) as `bard-captions.json`. Keep this upstream file intact and use the authors' labels and clip IDs when pairing it with media acquired through their dataset page under applicable terms. The authors label the release CC BY 4.0. Check footage rights separately. |
| [NBA Games](https://huggingface.co/datasets/choucsan/NBA_Games) | 189 full-game links, of which 166 have a separate play-by-play file. | `--nba-games` fetches the original `nba_games.jsonl` and lists the links. The root file has video IDs but omits official game IDs. Recover those from the per-game metadata before splitting and validate timing offsets before linking events to video timestamps. |
| [TrackID3x3](https://github.com/open-starlab/TrackID3x3#trackid3x3-dataset) | Real indoor, outdoor and drone 3x3 games with six on-court player boxes and partial pose annotations. | The authors link their release from the project page and license the dataset CC BY 4.0 unless noted. Use for detector or identity pretraining, and evaluate 5-on-5 broadcast performance independently. |
| [FineSports](https://github.com/PKU-ICST-MIPL/FineSports_CVPR2024#dataset--annotations) | Fine-grained action and spatiotemporal box annotations on 10,000 NBA clips. | The authors require a signed release agreement. Request it through their documented process if appropriate. |

BARD is suitable for supervised event recognition, while TrackID3x3 is suitable for vision pretraining. A play-by-play action such as an assist or made shot does not establish an off-ball screen, the available passing choices, or an early defensive cue. For tactical supervision, annotate checked possessions with the formation, coverage, branch and cue timestamp. Keep these labels distinct from outcome labels.

To add an authorized local clip to the catalog, supply your own JSON Lines annotations. A row needs a unique `clip_id`, shared `game_id` within a game, ISO `date` and public `source_url`. Optional fields are `source`, `video_url`, `annotations`, `annotation_scope`, `start_s` and `end_s`. Times are seconds on the identified media timeline. Do not use the game clock as a video seek offset without a mapping.

```json
{"clip_id":"cle-ind-g5-inbound","game_id":"0041700135","date":"2018-04-25","source":"nba-gamebook","source_url":"https://statsdmz.nba.com/pdfs/20180425/20180425_INDCLE_Book.pdf","annotations":{"action":"sideline_inbound","receiver":"LeBron James"},"annotation_scope":"whole-clip"}
```

```bash
python3 tools/collect.py videos --offline --annotations local-annotations.jsonl \
  --out data/film --local cle-ind-g5-inbound=/path/to/authorized-clip.mp4
```

The output adds the local file's SHA-256 and size without including its path or copying media. Keep the path mapping in your local training environment. `--without-examples` can produce a manifest limited to your supplied records.

## Split and leakage control

- Split whole games chronologically into train, validation and test. For a larger research benchmark, a 70%, 15%, 15% split by date is a starting point. Keep all games on a boundary date in one partition. Freeze the cutoffs and list actual dates and counts with reported results. The trainer's default is documented separately in [the Azure guide](../azure/README.md). Treat the three December games as a smoke test, with Dec. 23 earlier and both Dec. 28 games later.
- Keep replay angles, overlapping windows and alternate exports of a possession in the same split. When mixing sources, join on the official game ID or verified date and matchup before splitting, and check for duplicate clips.
- In anticipation experiments, features stop at the chosen freeze frame. Later frames may establish the ground-truth label only. Fit normalization, thresholds and model selection on train and validation. Keep held-out results tied to the frozen model and report a simple baseline.
- Use published source splits when benchmarking against a paper, but check game membership first. Report out-of-domain tests separately for 3x3, different cameras, or modern NBA clips.
