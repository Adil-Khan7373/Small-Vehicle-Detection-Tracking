
"""Custom small-vehicle tracker: Kalman motion + conservative appearance + gated Hungarian matching."""

from collections import deque

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


# ---------------------------------------------------------
# TRACKER CONFIGURATION
# ---------------------------------------------------------

HIGH_CONF = 0.25
GATE = 9.21

MIN_HITS = 3
MAX_AGE = 15

MOVE_WINDOW = 10
MOVE_FRAC = 0.5

POS_STD = 0.05
VEL_STD = 0.10
MEAS_STD = 0.05

INIT_POS_STD = 0.30
INIT_VEL_STD = 0.50

UNMATCHED_COST = 5.0

# Appearance is deliberately a weak secondary cue.
APPEARANCE_WEIGHT = 0.5

# Avoid unreliable colour features from extremely small crops.
MIN_APPEARANCE_WIDTH = 24
MIN_APPEARANCE_HEIGHT = 24
MIN_APPEARANCE_PIXELS = 24 * 24


# ---------------------------------------------------------
# KALMAN FILTER MODEL
# State: [x, y, vx, vy]
# Measurement: [x, y]
# ---------------------------------------------------------

F = np.array([
    [1, 0, 1, 0],
    [0, 1, 0, 1],
    [0, 0, 1, 0],
    [0, 0, 0, 1]
], dtype=float)

H = np.array([
    [1, 0, 0, 0],
    [0, 1, 0, 0]
], dtype=float)


def foot(box):
    """Return bottom-centre position and box height."""
    pos = np.array([
        (box[0] + box[2]) / 2,
        box[3]
    ])

    height = max(box[3] - box[1], 8.0)

    return pos, height


# ---------------------------------------------------------
# APPEARANCE DESCRIPTOR
# ---------------------------------------------------------

def normalize_histogram(hist):
    """L1-normalise a histogram so that its bins sum to 1."""
    hist = np.asarray(hist, dtype=np.float32).reshape(-1)

    total = float(np.sum(hist))

    if total <= 1e-12:
        return None

    return hist / total


def appearance_descriptor(frame, box):
    """
    Extract an HSV histogram.

    Small crops are ignored because they contain too much
    background relative to the vehicle.
    """

    if frame is None:
        return None

    height, width = frame.shape[:2]

    x1, y1, x2, y2 = np.asarray(box[:4], dtype=float)

    x1 = max(0, int(x1))
    y1 = max(0, int(y1))
    x2 = min(width, int(np.ceil(x2)))
    y2 = min(height, int(np.ceil(y2)))

    crop_width = x2 - x1
    crop_height = y2 - y1

    if crop_width < MIN_APPEARANCE_WIDTH:
        return None

    if crop_height < MIN_APPEARANCE_HEIGHT:
        return None

    if crop_width * crop_height < MIN_APPEARANCE_PIXELS:
        return None

    crop = frame[y1:y2, x1:x2]

    if crop.size == 0:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    hist = cv2.calcHist(
        [hsv],
        [0, 1],
        None,
        [16, 8],
        [0, 180, 0, 256]
    )

    # IMPORTANT: Bhattacharyya distance requires L1
    # normalised probability distributions.
    return normalize_histogram(hist)


def appearance_distance(a, b):
    """Bhattacharyya distance between L1-normalised histograms."""

    if a is None or b is None:
        return None

    coefficient = np.sum(
        np.sqrt(
            np.maximum(a, 0) *
            np.maximum(b, 0)
        )
    )

    coefficient = float(np.clip(coefficient, 0.0, 1.0))

    return float(np.sqrt(1.0 - coefficient))


# ---------------------------------------------------------
# TRACK OBJECT
# ---------------------------------------------------------

class Track:

    def __init__(self, det, appearance=None):

        pos, self.h = foot(det)

        self.x = np.array([
            pos[0],
            pos[1],
            0.0,
            0.0
        ])

        self.P = (
            np.diag([
                INIT_POS_STD,
                INIT_POS_STD,
                INIT_VEL_STD,
                INIT_VEL_STD
            ]) ** 2
        ) * self.h ** 2

        self.id = None

        self.hits = 1
        self.misses = 0

        self.confirmed = False
        self.moving = False

        self.trail = deque(
            [pos],
            maxlen=MOVE_WINDOW + 1
        )

        self.det = det.copy()

        self.appearance = (
            None if appearance is None
            else appearance.copy()
        )

    def predict(self):

        Q = (
            np.diag([
                POS_STD,
                POS_STD,
                VEL_STD,
                VEL_STD
            ]) ** 2
        ) * self.h ** 2

        self.x = F @ self.x

        self.P = (
            F @ self.P @ F.T + Q
        )

        self.misses += 1

    def _S(self, det):

        measurement_noise = (
            MEAS_STD * self.h
        ) ** 2 * (
            1 + 4 * (1 - det[4])
        )

        return (
            H @ self.P @ H.T
            + measurement_noise * np.eye(2)
        )

    def distance(self, det):
        """Mahalanobis distance between prediction and detection."""

        z = foot(det)[0]

        innovation = z - H @ self.x

        S = self._S(det)

        return float(
            innovation @ np.linalg.solve(
                S,
                innovation
            )
        )

    def update(self, det, appearance=None):

        z, new_height = foot(det)

        S = self._S(det)

        K = (
            self.P @ H.T @ np.linalg.inv(S)
        )

        innovation = z - H @ self.x

        self.x = self.x + K @ innovation

        # Joseph-form covariance update.
        I_KH = np.eye(4) - K @ H

        R = S - H @ self.P @ H.T

        self.P = (
            I_KH @ self.P @ I_KH.T
            + K @ R @ K.T
        )

        self.P = 0.5 * (
            self.P + self.P.T
        )

        self.h = (
            0.7 * self.h
            + 0.3 * new_height
        )

        self.hits += 1
        self.misses = 0

        self.det = det.copy()

        self.trail.append(
            self.x[:2].copy()
        )

        travelled = np.linalg.norm(
            self.trail[-1] - self.trail[0]
        )

        self.moving = (
            travelled >= MOVE_FRAC * self.h
        )

        # Update appearance conservatively.
        if appearance is not None:

            if self.appearance is None:

                self.appearance = appearance.copy()

            else:

                blended = (
                    0.9 * self.appearance
                    + 0.1 * appearance
                )

                # Re-normalise using L1, not L2.
                normalized = normalize_histogram(blended)

                if normalized is not None:
                    self.appearance = normalized


# ---------------------------------------------------------
# CUSTOM HUNGARIAN ASSOCIATION
# ---------------------------------------------------------

def match(tracks, dets, features):

    nt = len(tracks)
    nd = len(dets)

    if nt == 0 or nd == 0:

        return (
            [],
            list(range(nt)),
            list(range(nd))
        )

    size = nt + nd

    cost = np.full(
        (size, size),
        1e6,
        dtype=float
    )

    # Real track-detection associations.
    for i, track in enumerate(tracks):

        for j, det in enumerate(dets):

            md = track.distance(det)

            # Reject invalid motion associations before assignment.
            if md > GATE:
                continue

            app = appearance_distance(
                track.appearance,
                features[j]
            )

            value = md / GATE

            if app is not None:
                value += APPEARANCE_WEIGHT * app

            cost[i, j] = value

        # Dedicated unmatched option for each track.
        cost[i, nd + i] = UNMATCHED_COST

    # Dedicated unmatched option for each detection.
    for j in range(nd):

        cost[nt + j, j] = UNMATCHED_COST

    # Dummy-to-dummy assignments.
    cost[nt:, nd:] = 0.0

    rows, cols = linear_sum_assignment(cost)

    pairs = [
        (i, j)
        for i, j in zip(rows, cols)
        if (
            i < nt
            and j < nd
            and cost[i, j] < UNMATCHED_COST
        )
    ]

    used_tracks = {
        i for i, _ in pairs
    }

    used_detections = {
        j for _, j in pairs
    }

    free_tracks = [
        i for i in range(nt)
        if i not in used_tracks
    ]

    free_detections = [
        j for j in range(nd)
        if j not in used_detections
    ]

    return pairs, free_tracks, free_detections


# ---------------------------------------------------------
# MAIN TRACKER
# ---------------------------------------------------------

class Tracker:

    def __init__(self):

        self.tracks = []

        self.next_id = 1

    def update(self, dets, frame=None):
        """
        Input:
            dets: Nx5 array [x1, y1, x2, y2, confidence]
            frame: optional BGR image

        Output:
            List of (track_id, bounding_box, confidence)
        """

        dets = np.asarray(
            dets,
            dtype=float
        ).reshape(-1, 5)

        features = [
            appearance_descriptor(frame, det)
            for det in dets
        ]

        # Predict all existing tracks.
        for track in self.tracks:
            track.predict()

        # Separate strong and weak detections.
        high_idx = np.flatnonzero(
            dets[:, 4] >= HIGH_CONF
        )

        low_idx = np.flatnonzero(
            dets[:, 4] < HIGH_CONF
        )

        high = dets[high_idx]
        low = dets[low_idx]

        high_features = [
            features[i] for i in high_idx
        ]

        low_features = [
            features[i] for i in low_idx
        ]

        # First association pass: strong detections.
        pairs, free_tracks, free_detections = match(
            self.tracks,
            high,
            high_features
        )

        for i, j in pairs:

            self.tracks[i].update(
                high[j],
                high_features[j]
            )

        # Second association pass: weak detections can rescue
        # confirmed tracks, but cannot create new tracks.
        confirmed_indices = [
            i for i in free_tracks
            if self.tracks[i].confirmed
        ]

        remaining_tracks = [
            self.tracks[i]
            for i in confirmed_indices
        ]

        low_pairs, _, _ = match(
            remaining_tracks,
            low,
            low_features
        )

        for ri, j in low_pairs:

            original_index = confirmed_indices[ri]

            self.tracks[original_index].update(
                low[j],
                low_features[j]
            )

        # Create new tracks from unmatched strong detections.
        for j in free_detections:

            det = high[j]

            duplicate = False

            for track in self.tracks:

                if track.misses <= 1:

                    md = track.distance(det)

                    if md <= GATE * 0.35:

                        duplicate = True
                        break

            if not duplicate:

                self.tracks.append(
                    Track(
                        det,
                        high_features[j]
                    )
                )

        # Confirm tracks and generate output.
        output = []

        for track in self.tracks:

            if (
                not track.confirmed
                and track.misses == 0
                and track.hits >= MIN_HITS
                and track.moving
            ):

                track.confirmed = True
                track.id = self.next_id

                self.next_id += 1

            if (
                track.confirmed
                and track.moving
                and track.misses == 0
            ):

                output.append((
                    track.id,
                    track.det[:4],
                    track.det[4]
                ))

        # Remove expired tracks.
        self.tracks = [
            track
            for track in self.tracks
            if track.misses <= (
                MAX_AGE if track.confirmed else 2
            )
        ]

        return output
