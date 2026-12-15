# Run READ on your own footage

Use a single camera shot with a constant frame rate. Pick a cutoff before the action you want to forecast, while the ball handler and all ten players are visible. Frame numbers start at zero.

1. **Mark the floor.** Install the packages listed in `vision/requirements.txt` and use a local YOLOv8n COCO ONNX export. Extract two stills at the cutoff and about half a second earlier. On each still, record at least four visible court landmarks in pixels and their matching coordinates in feet. Save them in `floor.json` using the [calibration format](README.md#1-pick-the-cutoff-and-mark-the-floor). Keep the attacking basket on the left throughout.

   ```sh
   python vision/video_to_read.py stills clip.mp4 --cut-frame 54 --out-dir review
   ```

2. **Review the detections.** The tracker draws numbered boxes on the endpoint stills. Assign five offensive and five defensive players and identify the handler in `roles.json` using the [assignment format](README.md#2-track-and-check-both-observations). If a box misses a visible foot or an ID changes, enter the correction for that frame. If a foot is hidden and there is no reliable observed position, choose an earlier cutoff or a different clip.

   ```sh
   python vision/video_to_read.py track clip.mp4 --cut-frame 54 \
     --model yolov8n.onnx --calibration floor.json \
     --review-dir review --out review/tracks.json
   python vision/video_to_read.py snapshot review/tracks.json \
     --assignments roles.json --out read-input.json --report review/evidence.json
   ```

3. **Open the forecast.** In the READ film room, choose **Test your own tracking** and select `read-input.json`. That file contains two time-aligned, ten-player court snapshots and the known handler. The movie and YOLO model stay on your machine. Use `review/evidence.json` to check which points came from detections and which were corrected by hand.

For **Team patterns**, keep the snapshots 0.50–0.65 seconds apart. The default satisfies both browser models at standard broadcast frame rates. Use `--history-frames` if you need an exact gap.

YOLO can include officials or spectators and swap player IDs during overlaps. Floor projection cannot recover hidden feet or true 3D positions. A pan or zoom needs an updated calibration at or before the affected frame. The pipeline stops at the specified cutoff, so the browser can score the situation from the two snapshots. To compare the forecast with the actual play, watch the rest of the source clip separately.
