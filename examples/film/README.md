# Broadcast forecast inputs

For v2, [the film audit](../../reports/v2-film.json) compares the original and updated two-snapshot models. The three landscape files reproduce the reviewed coordinates in the latest video. [Their manifest](landscape.json) lists handlers, source video hashes, freeze frames and pass releases. Only two observations and the handler enter the position model. Run `python tools/check_film.py` from the project root to score all seven cutoffs.

## Earlier pilot

These four checked examples use numeric court and player annotations from two Cleveland possessions. The geometry files include public source references, SHA-256 fingerprints, and the court coordinate convention. Each model input ends at its forecast cutoff.

| Example | Call | Next action on film |
| --- | --- | --- |
| `ha-pass` | Pass | Pass |
| `ha-shot` | Shot | Shot |
| `second-pass` | Drive | Pass |
| `second-shot` | Other | Shot |

Each `*.prediction.json` records the call for its corresponding `*.input.json` using the frozen on-ball weights. To recreate the input and score it from the repository root:

```sh
python3 -B tools/film.py convert examples/film/ha-shot.geometry.json scratch/ha-shot.input.json
python3 -B src/forecast.py predict --weights examples/model/fitted.json --input scratch/ha-shot.input.json
```

You can also select an `*.input.json` file in **Test your own tracking** in the READ film room. For a new clip, use the [video-to-browser workflow](../../vision/BROWSER.md).

The model uses two positions per player and the manually identified handler. The Allen shot freeze uses a camera alignment from 0.2 seconds earlier. The Indiana inbound mark is approximate because the inbounder is partially obscured. The clips were selected retrospectively as examples.

The table above uses the pilot weights. The website's tracking importer now uses the two larger Azure models. The [reviewed YOLO example](reviewed-yolo.json) is a separate two-frame input from the Harden possession. The [review record](reviewed-yolo-evidence.json) shows 18 detections and two manual replacements. The Azure on-ball model calls Other on that input and misses the upcoming pass. The pilot's correct example uses different weights and reviewed coordinates.
