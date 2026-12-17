"""Detect and track small moving vehicles.   python run.py --video traffic.mp4"""
import argparse
import os
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from detector import Detector
from tracker import Tracker

W, H, FPS, SMALL = 1280, 720, 10, 40     # target video format; "small" = longest side < 40 px


def read_clip(path):
    """Yield 1280x720 frames at 10 FPS from any video (drops frames by timestamp)."""
    cap = cv2.VideoCapture(path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    i, next_t = 0, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i / src_fps >= next_t - 1e-6:
            next_t += 1 / FPS
            yield cv2.resize(frame, (W, H))
        i += 1
    cap.release()


def hardware():
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return f"CPU {platform.processor() or platform.machine()}, {os.cpu_count()} threads"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="out")
    ap.add_argument("--model", default="yolo26n.pt")
    ap.add_argument("--imgsz", type=int, default=1280, help="keep 1280: no shrinking of 720p")
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--tiles", action="store_true", help="run the detector on 4 zoomed tiles")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    detector, tracker = Detector(a.model, a.imgsz, a.conf, a.tiles), Tracker()
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    clip = cv2.VideoWriter(str(out / "clip_720p10.mp4"), fourcc, FPS, (W, H))
    video = cv2.VideoWriter(str(out / "new_tracked.mp4"), fourcc, FPS, (W, H))
    mot = open(out / "tracks.txt", "w")

    t_det, t_trk, sizes, n = [], [], {}, 0
    for n, frame in enumerate(read_clip(a.video), 1):
        clip.write(frame)
        t0 = time.perf_counter()
        dets = detector(frame)
        t1 = time.perf_counter()
        tracked = tracker.update(dets, frame)
        t2 = time.perf_counter()
        t_det.append(t1 - t0)
        t_trk.append(t2 - t1)

        for tid, (x1, y1, x2, y2), conf in tracked:
            sizes.setdefault(tid, []).append(max(x2 - x1, y2 - y1))
            mot.write(f"{n},{tid},{x1:.1f},{y1:.1f},{x2 - x1:.1f},{y2 - y1:.1f},{conf:.3f},-1,-1,-1\n")
            color = tuple(int(c) for c in np.random.RandomState(tid).randint(60, 255, 3))
            cv2.rectangle(frame, (int(x1), int(y1)),(int(x2), int(y2)), (0, 0, 255), 3)
            cv2.putText(frame, f"ID {tid}", (int(x1), max(15, int(y1) - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        video.write(frame)
    for f in (clip, video, mot):
        f.release() if hasattr(f, "release") else f.close()

    if n == 0:
        raise SystemExit("no frames read - check the video path")
    det_ms, trk_ms = 1000 * np.mean(t_det), 1000 * np.mean(t_trk)
    small = sum(np.median(s) < SMALL for s in sizes.values())
    short = sum(len(s) < FPS for s in sizes.values())
    print(f"\nframes         {n} ({n / FPS:.1f} s)" + ("   <- brief asks for >= 30 s" if n < 300 else ""))
    print(f"tracks         {len(sizes)}  (small, <{SMALL} px: {small})")
    print(f"short tracks   {short}  (<1 s: likely ID breaks or false alarms, check the video)")
    print(f"detector       {det_ms:.1f} ms/frame")
    print(f"tracker        {trk_ms:.2f} ms/frame")
    print(f"pipeline       {1000 / (det_ms + trk_ms):.1f} FPS  (detect + track, excludes video I/O)")
    print(f"hardware       {hardware()}")
    print(f"files          {out}/tracked.mp4  {out}/tracks.txt  {out}/clip_720p10.mp4")


if __name__ == "__main__":
    main()
