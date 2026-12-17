# Small Vehicle Detection & Tracking (720p @ 10 FPS)

Detects and tracks moving small two-wheelers in 720p, 10 FPS traffic video while suppressing parked vehicles. Detection uses pretrained YOLO26n with optional overlapping-tile inference. Tracking—including motion prediction, association, movement confirmation, and lifecycle—is implemented from scratch using NumPy, SciPy Hungarian assignment, and OpenCV. No external tracking libraries are used.

## 1. Setup & Deliverables

- `run.py` — detection and tracking pipeline.
- `detector.py` — YOLO26n detection and optional tiling.
- `tracker.py` — custom Kalman filter, association, and lifecycle.
- `requirements.txt` — dependencies.
- `clip.mp4` — input video.
- `out/tracked.mp4` — annotated output.
- `out/tracks.txt` — per-frame tracking results.

```bash
pip install -r requirements.txt
python run.py --video clip.mp4
```

Optional tiled detection: `--tiles`.

## 2. Source Data & Licenses

- **Clip:** (https://mega.nz/file/IldAhCIT#xVTvUgPd8KjQAODWoKH1mSWbkOAonBoOznwNodok1lk)].
  the clip is attached in the google drive named clip_720p_10fps and the output is named as tracked clip
- **Resolution:** 1280×720.
- **Frame rate:** 10 FPS.
- **Duration:** 60 seconds (600 frames).
- **Weights:** Pretrained YOLO26n via Ultralytics.

## 3. Assumptions & Definitions

- **Target:** Bicycle and motorcycle detections.
- **Small:** Bounding-box longest side below 40 px.
- **Moving:** At least 3 hits and net displacement ≥ 0.5 × bounding-box height.
- **Stationary:** Tracks failing the movement threshold are not confirmed.
- **Camera:** Fixed-camera assumption; no camera-motion compensation.

## 4. Detection & Small-Object Handling

- YOLO26n pretrained detector, using `model.predict()`.
- Confidence threshold: 0.05.
- Inference resolution: 1280×720.
- Optional four overlapping tiles to improve small-object detection.
- Tile detections are mapped to full-frame coordinates and merged using NMS.
- Bicycle and motorcycle classes are retained.

## 5. Tracker Design (From Scratch)

**Motion:** Four-state constant-velocity Kalman filter `[x, y, vx, vy]`, using the bounding-box bottom-centre as the reference point. Noise is scaled by vehicle box height.

**Association:** Mahalanobis-distance gating (9.21) followed by Hungarian assignment. Dedicated unmatched options prevent forced associations.

**Two-stage matching:** High-confidence detections (≥0.25) are matched first. Low-confidence detections can recover confirmed tracks but cannot create new tracks.

**Appearance:** 16×8 HSV histogram with L1 normalization and Bhattacharyya distance. Appearance is a secondary cue and is disabled for crops smaller than 24×24 px.

**Lifecycle:** Tentative tracks require 3 hits and sufficient movement before receiving an ID. Confirmed tracks survive up to 15 missed frames; tentative tracks expire after 2 missed frames.

## 6. Measured Performance & Hardware

**Hardware:** Intel CPU, 24 logical threads.

| Metric | Result |
|---|---:|
| Frames | 600 |
| Duration | 60 s |
| Total tracks | 50 |
| Small tracks (<40 px) | 11 |
| Short tracks (<1 s) | 5 |
| Detector latency | 72.3 ms/frame |
| Tracker latency | 2.03 ms/frame |
| Pipeline throughput | 13.5 FPS |

Pipeline throughput excludes video I/O and encoding. Results are from one measured run.

## 7. Observed Failures & One-Week Next Steps

- **ID switching:** Closely overlapping motorcycles can exchange IDs. Improve association with stronger appearance and motion constraints.
- **Duplicate tracks:** Multiple detections around one vehicle can create duplicate IDs. Improve duplicate suppression.
- **Small-object appearance:** Tiny crops provide unreliable colour information. Evaluate lightweight learned appearance descriptors.
- **Confirmation delay:** Three-hit movement confirmation delays ID assignment. Evaluate adaptive confirmation thresholds.
- **CPU latency:** Detector throughput varies across runs. Benchmark repeated runs and investigate quantization or GPU acceleration.
