# READ media

These scripts build portrait H.264 videos at 1080 × 1350 and 30 fps. They render original graphics and synthesize the score locally. The folder contains source code only. It does not ship source footage, exports from the tracking data, fonts, or finished videos.

Install the Python requirements below and an FFmpeg build with the `libx264` and AAC encoders on your PATH. On Linux, install DejaVu Sans or Liberation Sans. The scripts use Arial and DIN Condensed when available. To set fonts explicitly, pass their file paths in `READ_DISPLAY_FONT`, `READ_TEXT_FONT`, and `READ_BOLD_FONT`.

```sh
python3 -m pip install -r media/requirements.txt
```

## READ Azure

The 25-second Azure cut uses the frozen tactical reports in `reports/tactic-replays.json` and `reports/tactic.json`. It shows a kick-out match, a missed screen, and performance over the full held-out set. Players appear as abstract markers with role labels.

From the repository root:

```sh
python3 media/azure_cut.py --output READ-Azure.mp4
```

Set `--replays` and `--metrics` to use copies stored elsewhere. Both still review and silent export use the same graphics as the full render.

## READ Playbook

Use the pattern trainer's `replays.json` and `metrics.json`. The 25-second cut uses the exact held-out examples named in `playbook.py`, with no film input. The captions describe proxy labels and the delay from the forecast cutoff to the tracking label. The example replays were selected for visual clarity. The closing metrics cover all eligible held-out windows.

```sh
python3 media/playbook.py \
  --replays /path/to/patterns/replays.json \
  --metrics /path/to/patterns/metrics.json \
  --output READ-Playbook.mp4
```

## READ LinkedIn

The 36-second broadcast edition requires the two authorized source cuts at their original dimensions and timing. Put them in one folder as `ha.mp4` (Cleveland–Brooklyn, 1080p, 30 fps) and `second.mp4` (Indiana–Cleveland, 720p, 60 fps). Provide the display `scene.json`, film inference outputs and manifest, and the action model's held-out `replays.json`. In the original workspace these inputs were `work/shot`, `work/shot/lock/scene.json`, `read-build/film`, and `read-build/model/replays.json`, respectively. The edition uses original music and excludes source audio.

```sh
python3 media/broadcast.py \
  --film /path/to/film \
  --geometry /path/to/scene.json \
  --film-predictions /path/to/film-predictions \
  --replays /path/to/action-model/replays.json \
  --output READ-LinkedIn.mp4
```

Either script accepts `--samples /path/to/stills` for a still review, or `--silent` for video only. To select a specific FFmpeg binary, use `--ffmpeg /path/to/ffmpeg`. Without FFmpeg, `--silent` requires an OpenCV build with an H.264 encoder.
