"""YOLO detector for two-wheelers, with an optional tiling mode for tiny objects."""
import numpy as np
from torchvision.ops import nms
import torch
from ultralytics import YOLO

TWO_WHEELERS = [1, 3]      # COCO class ids: bicycle, motorcycle


def split_tiles(frame, overlap=0.2):
    """Four overlapping tiles. The overlap is wider than a small vehicle, so every
    vehicle appears whole in at least one tile."""
    h, w = frame.shape[:2]
    tw, th = int(w / 2 * (1 + overlap)), int(h / 2 * (1 + overlap))
    for y in (0, h - th):
        for x in (0, w - tw):
            yield frame[y:y + th, x:x + tw], x, y


class Detector:
    def __init__(self, model="yolo26n.pt", imgsz=1280, conf=0.05, tiles=False):
        self.model, self.imgsz, self.conf, self.tiles = YOLO(model), imgsz, conf, tiles
        self(np.zeros((720, 1280, 3), np.uint8))          # warm-up, so timing is fair

    def __call__(self, frame):
        """Returns an (N, 5) array: x1, y1, x2, y2, confidence."""
        pieces = list(split_tiles(frame)) if self.tiles else [(frame, 0, 0)]
        results = self.model.predict([p[0] for p in pieces], imgsz=self.imgsz,
                                     conf=self.conf, classes=TWO_WHEELERS, verbose=False)
        out = []
        for res, (img, ox, oy) in zip(results, pieces):
            b = res.boxes.data.cpu().numpy()[:, :5]
            if self.tiles:                                 # drop boxes cut by an inner tile edge
                th, tw = img.shape[:2]
                keep = ((b[:, 0] > 2) | (ox == 0)) & ((b[:, 1] > 2) | (oy == 0)) \
                     & ((b[:, 2] < tw - 2) | (ox + tw >= frame.shape[1])) \
                     & ((b[:, 3] < th - 2) | (oy + th >= frame.shape[0]))
                b = b[keep]
            b[:, [0, 2]] += ox
            b[:, [1, 3]] += oy
            out.append(b)
        dets = np.concatenate(out) if out else np.zeros((0, 5), np.float32)
        if self.tiles and len(dets):                       # same vehicle seen in two tiles
            dets = dets[nms(torch.from_numpy(dets[:, :4]), torch.from_numpy(dets[:, 4]), 0.5).numpy()]
        return dets
