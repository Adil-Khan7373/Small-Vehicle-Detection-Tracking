# Small Vehicle Detection & Tracking

Finds small two-wheelers in 720p / 10 FPS traffic video and gives each moving one a stable ID.
Detector: YOLO26 (pretrained). Tracker: written from scratch (numpy + scipy).

## Run

```bash
pip install -r requirements.txt
python run.py --video traffic.mp4          # add --tiles for the zoomed-tile detector
```

Any video works: `run.py` resizes it to 1280x720 and drops frames to 10 FPS by timestamp.
Outputs go to `out/`: `tracked.mp4` (boxes + IDs), `tracks.txt` (MOT format), `clip_720p10.mp4` (the clip to submit).
The terminal prints track counts, throughput and hardware. Paste those numbers below.

**Clip source:** _fill in: where the video came from, licence, 30+ s, what conditions it contains._

## Assumptions
- **Small** = longest box side < 40 px. The summary reports how many tracks are small.
- **Moving** = the track travelled at least 0.5x its own box height within the last 1 s (10 frames). Height is used, not pixels, because a far-away bike moves fewer pixels than a near one. Parked vehicles never get an ID.
- Fixed camera. Bicycle and motorcycle are treated as one class (the detector often mixes them).

## Detection
- Pretrained `yolo26n.pt`: small, fast, runs on one consumer GPU or a CPU. Swap `--model` for `yolo26s.pt` if accuracy matters more than speed.
- Small-object fix 1: run at `--imgsz 1280`, the native width. The default of 640 would halve a 20 px bike to 10 px.
- Small-object fix 2 (optional `--tiles`): 4 overlapping tiles, each upscaled, merged with NMS. Slower (4 detector passes); use it when full-frame misses bikes.
- Confidence threshold is very low (0.05). The tracker decides what to trust.

## Tracker
- **Motion model:** constant-velocity Kalman filter, state `[x, y, vx, vy]` at the box's bottom-centre (the point that touches the road). All noise is a fraction of box height, so tiny boxes get tiny noise.
- **Association cost:** Mahalanobis distance of the detection to the prediction, gated at chi-square 99 %, solved with the Hungarian algorithm. IoU is not used: at 10 FPS a small fast bike moves more than its own width between frames, so boxes do not overlap.
- **Two passes:** confident detections (>= 0.25) match first. Weak detections can then only rescue confirmed tracks. They can never start a track.
- **Birth:** a new track is tentative. It is confirmed after 3 matches **and** movement. Only then does it get an ID and appear in the output.
- **Death:** tentative tracks die after 3 missed frames. Confirmed tracks survive 15 missed frames (1.5 s) to ride out occlusion.

## Throughput
_Fill in from the `run.py` summary:_

| Hardware | Detector ms/frame | Tracker ms/frame | Pipeline FPS |
|---|---:|---:|---:|
| Intel CPU (24 threads) | 72.3 | 2.03 | 13.5 |

## Where it fails (expected, check against your clip)
1. **Missed detections.** Bikes under about 20 px, or bikes hidden behind cars, get dropped by the detector. The track breaks and comes back with a new ID once it is older than 1.5 s.
2. **Crossing and turning.** Constant velocity cannot predict a turn or a sudden stop, and there is no appearance cue. Two bikes that cross closely can swap IDs.
3. **Start-up delay and slow traffic.** A vehicle shows up about 3 to 5 frames after it appears (no back-fill), and one crawling in a queue can look parked.

**First fix with another week:** fine-tune the detector on small two-wheelers from this camera (it removes failure 1 and part of 2), then add a small appearance embedding to the matching cost for crossings.
