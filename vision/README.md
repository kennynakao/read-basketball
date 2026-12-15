# Convert a video prefix into READ input

Use this offline tool for one constant-frame-rate camera shot. It runs a local YOLOv8n person detector, associates detections as new frames arrive, and exports two manually reviewed five-on-five observations. It needs a camera-to-court calibration and a person to select the ten roles and the known ball handler.

For the shortest path from your own clip to the browser, see [Run READ on your own footage](BROWSER.md).

## Setup

From the repository root, use Python 3.9 or later. A local COCO YOLOv8n ONNX export is required. The supported model accepts one 640 × 640 image as `[1,3,640,640]` and gives a raw `[1,84,8400]` output before non-maximum suppression. Other architectures, class counts, resolutions, and ONNX exports with embedded NMS are outside this contract. Use weights you are authorized to use. No video, customer data, or model weights are distributed with this tool.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r vision/requirements.txt
```

## 1. Pick the cutoff and mark the floor

Frame indexes are zero-based. The cutoff is included. By default the first observation is at least half a second earlier, rounded to the next whole frame if needed. Specify `--history-frames 15` for an exact 15-frame gap in 30 fps footage. Use `--start-frame` after any broadcast cut and at or before the prior observation. A start several frames earlier helps identity matching.

```sh
python vision/video_to_read.py stills YOUR_CLIP.mp4 --cut-frame 32 --out-dir review
```

Use the generated full-resolution PNGs to mark four painted floor intersections. Enter image pixels from the upper left and matching court coordinates in feet. Set the attacking basket at the left end, with its center at `[5.25,25]`. Court `x` is lengthwise from the left baseline and `y` is across the width. Use the same sideline convention throughout one play. READ expects 94 × 50 ft NBA court coordinates.

The following example uses the four corners of the left painted lane. Replace the image coordinates, dimensions and frame number for your shot. Choose points with as much image separation as possible. An additional known floor point makes a mislabeled quadrilateral easier to catch.

```json
{
  "imageSize": [1920, 1080],
  "keyframes": [
    {
      "frame": 17,
      "imagePoints": [[504, 538], [1106, 580], [982, 728], [304, 678]],
      "courtPoints": [[0, 17], [19, 17], [19, 33], [0, 33]]
    }
  ]
}
```

For a static camera use one calibration marked at or before the prior observation. For a pan or zoom, add independent anchors for the two exact endpoints. Maps hold forward until replaced. A map marked after an observation can never be applied to it. The tool rejects calibration records beyond the specified cutoff. Use a new tracking interval for each camera shot.

An optional `"teamColors": {"A":["#eeeef0"],"B":["#272830"]}` gives the tracker torso-color cues. These labels are only hints for reviewing identities.

## 2. Track and check both observations

```sh
python vision/video_to_read.py track YOUR_CLIP.mp4 \
  --model YOUR_YOLOV8N.onnx --calibration floor.json \
  --start-frame 12 --cut-frame 32 --review-dir review --out tracks.json
```

Inspect `review/tracks-17.jpg` and `review/tracks-32.jpg`. Match each player to a numerical ID and verify the point at the box's bottom center. Association uses immediate observations, short-term motion, and jersey appearance. The detector finds people generally and can misidentify officials or spectators. Use the film to distinguish them. `--stride 1` evaluates every frame and can improve association at extra cost. The two exact endpoints are always evaluated.

Create an assignment JSON with five offensive roles, five defensive roles and a known offensive ball handler. The IDs below are examples. To repair an identity break, provide an endpoint-specific numeric ID in `frameOverrides`. For a visible player whose detection is lost or whose box bottom is inaccurate, provide a directly visible shoe or floor-contact pixel at that exact frame. Skip the forecast if a player is hidden or the handler cannot be verified.

```json
{
  "handler": "H",
  "roles": {
    "H": 3, "A": 6, "B": 9, "C": 10, "D": 4,
    "X1": 2, "X2": 7, "X3": 8, "X4": 1, "X5": 5
  },
  "frameOverrides": {
    "17": {"D": {"imageFoot": [1469, 505]}},
    "32": {"X2": 11}
  }
}
```

```sh
python vision/video_to_read.py snapshot tracks.json \
  --assignments roles.json --out input.json --report evidence.json
python src/forecast.py predict --weights YOUR_READ_WEIGHTS.json --input input.json
```

The evidence file records which entries used a YOLO observation and which used an explicitly marked foot. Share that evidence alongside predictions when it is useful to review the inputs. An optional `names` dictionary maps roles to display names in the exported READ case.

## Prefix guarantees and practical limits

- The frame loop ends at the requested cutoff. Detection, jersey votes, calibration selection, and ID updates use only the frames already seen. Export includes both precise endpoint observations and abstains if any role is missing. There is no identity backfill, inferred role, gap interpolation, or ball-handler inference.
- The video decoder handles compressed frames internally. Independence here is at the decoded image boundary. Present identical pixels through the cutoff to obtain identical model observations. Ordinary re-encoding can slightly change those pixels.
- Camera calibration uses the floor plane. Airborne feet, partially hidden players, lens distortion, and broadcast pan/zoom can move the box bottom away from the true floor position. This workflow assumes one camera shot and constant frame cadence. It does not supply a 3D pose or certify the accuracy of user-entered labels.
- The prior observation is 0.4–0.95 seconds before the cutoff. To evaluate forecasting, record the cutoff and role assignments before looking at the rest of the clip. This CLI can enforce which frames it receives. The reviewer is responsible for the evidence used to mark roles, handler and calibration.

## Verification

```sh
python -m unittest discover -s vision -v
```

On a local 30 fps Cleveland–Brooklyn broadcast excerpt, the pipeline processed frames 39 through 54 and exported all ten roles at both endpoints. Eighteen position marks came from reviewed detector boxes. Two visible shoe positions at frame 54 were marked manually because of player and official overlap. The resulting input parsed and ran through READ's forecast command.

Two additional clips shared identical decoded source pixels through frame 54 and had different frames after it. The tracker exported byte-identical JSON on those prefixes. These checks exercise the conversion and cutoff contract. They do not estimate detection accuracy across games or courts.

## Sources

The detector adapter expects [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) COCO detections and uses [OpenCV DNN](https://docs.opencv.org/4.x/d6/d0f/group__dnn.html) on the CPU. The online association and court projection are READ's own implementation. Local verification used a Cleveland–Brooklyn broadcast excerpt, James Harden to Jarrett Allen, March 1, 2026. The [NBA play-by-play](https://www.nba.com/game/cle-vs-bkn-0022500869/play-by-play) identifies the possession. The test clip and weights are not included.
