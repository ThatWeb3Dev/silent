"""Face tracking and mouth extraction.

Camera frame -> MediaPipe Face Mesh (478 points) -> eight stable points in the
68-point convention Auto-AVSR was trained with -> similarity transform onto the
model's mean face -> 96x96 grayscale mouth patch.

MediaPipe's legacy Face Mesh is used on purpose: its models ship inside the pip
wheel, so tracking works offline and needs no second download.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

SIDE = 96          # mouth patch the model expects (centre-cropped to 88 later)
FPS = 25.0         # frame rate the model was trained at
SMOOTH = 6         # +/- frames of landmark smoothing used by Auto-AVSR

# MediaPipe mesh indices for each group of the 68-point (iBUG) convention.
OUTER_LIP = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
INNER_LIP = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
LIPS = OUTER_LIP + INNER_LIP
MOUTH_68 = [61, 39, 37, 0, 267, 269, 291, 405, 314, 17, 84, 181, 78, 82, 13, 312, 308, 317, 14, 87]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]

# iBUG 28 (nose bridge), 33 (nose base), 36/39/42/45 (eye corners), 48/54 (mouth corners).
STABLE = [197, 2, 33, 133, 362, 263, 61, 291]
# The same eight points on Auto-AVSR's 256x256 mean face (20words_mean_face.npy).
REFERENCE = np.array([
    [128.489, 106.925], [128.870, 137.303], [92.522, 94.369], [112.772, 94.944],
    [145.525, 94.535], [166.677, 93.566], [107.168, 157.196], [152.193, 156.987],
], dtype=np.float32)


@dataclass
class Track:
    """Everything measured on one camera frame."""
    t: float
    pts: np.ndarray                 # (478, 2) pixels
    iod: float                      # distance between eye centres, pixels
    openness: float                 # inner lip gap / mouth width
    width: float                    # mouth width / iod
    jaw: float                      # nose-to-chin distance / iod
    shape: np.ndarray = field(repr=False, default=None)   # (40, 2) lips, head motion removed
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    luma: float = 0.0
    contrast: float = 0.0
    clipped: float = 0.0


@dataclass
class Stored:
    """The part of a frame kept (in memory only) until its sentence is decoded."""
    t: float
    lip68: np.ndarray               # (20, 2)
    stable: np.ndarray              # (8, 2)
    roi: np.ndarray                 # grayscale region around the mouth
    origin: tuple[int, int]         # top-left corner of roi in the frame
    openness: float


class FaceTracker:
    def __init__(self):
        import mediapipe as mp
        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False, max_num_faces=1, refine_landmarks=True,
            min_detection_confidence=0.5, min_tracking_confidence=0.5)

    def close(self):
        self._mesh.close()

    def __call__(self, t: float, gray: np.ndarray, rgb: np.ndarray) -> Track | None:
        rgb.flags.writeable = False
        res = self._mesh.process(rgb)
        if not res.multi_face_landmarks:
            return None
        h, w = gray.shape
        lm = res.multi_face_landmarks[0].landmark
        xyz = np.fromiter((c for p in lm for c in (p.x, p.y, p.z)), dtype=np.float32, count=len(lm) * 3).reshape(-1, 3)
        xyz *= (w, h, w)
        return measure(t, xyz, gray)


def measure(t: float, xyz: np.ndarray, gray: np.ndarray) -> Track | None:
    pts = xyz[:, :2].copy()
    h, w = gray.shape
    eye_r, eye_l = pts[RIGHT_EYE].mean(0), pts[LEFT_EYE].mean(0)
    axis = eye_l - eye_r
    iod = float(np.hypot(*axis))
    if iod < 12:      # too far away to read
        return None
    mouth_w = float(np.linalg.norm(pts[291] - pts[61])) + 1e-6
    gap = float(np.mean([np.linalg.norm(pts[a] - pts[b]) for a, b in ((13, 14), (82, 87), (312, 317))]))

    # Lip shape with position, roll and size of the head removed.
    c, s = axis / iod
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    lips = pts[LIPS]
    shape = ((lips - lips.mean(0)) @ rot) / iod

    yaw, pitch, roll = head_pose(xyz)
    x0, y0 = np.maximum(pts[:468].min(0).astype(int), 0)
    x1, y1 = np.minimum(pts[:468].max(0).astype(int) + 1, (w, h))
    face = gray[y0:y1:2, x0:x1:2]
    if face.size == 0:
        return None
    return Track(
        t=t, pts=pts, iod=iod, openness=gap / mouth_w, width=mouth_w / iod,
        jaw=float(np.linalg.norm(pts[152] - pts[1])) / iod, shape=shape,
        yaw=yaw, pitch=pitch, roll=roll,
        luma=float(face.mean()), contrast=float(face.std()),
        clipped=float(((face < 8) | (face > 247)).mean()))


def head_pose(xyz: np.ndarray) -> tuple[float, float, float]:
    """Yaw, pitch, roll in degrees from the 3D mesh. Zero means facing the camera."""
    across = xyz[263] - xyz[33]                 # outer eye corners
    down = xyz[152] - xyz[10]                   # forehead to chin
    yaw = math.degrees(math.atan2(across[2], math.hypot(across[0], across[1])))
    pitch = math.degrees(math.atan2(down[2], math.hypot(down[0], down[1])))
    roll = math.degrees(math.atan2(across[1], across[0]))
    return yaw, pitch, roll


def lighting_score(tr: Track) -> float:
    """0..1 from measured face brightness, contrast and clipping."""
    bright = 1.0 - min(1.0, abs(tr.luma - 128.0) / 105.0) ** 2
    contrast = min(1.0, tr.contrast / 32.0)
    return float(np.clip(bright * (0.4 + 0.6 * contrast) * (1.0 - min(1.0, tr.clipped * 2)), 0, 1))


def store(tr: Track, gray: np.ndarray) -> Stored:
    """Copy just the mouth region, at no more than about twice the model's resolution."""
    h, w = gray.shape
    cx, cy = tr.pts[MOUTH_68].mean(0)
    half = 1.45 * tr.iod
    x0, y0 = int(max(0, cx - half)), int(max(0, cy - half))
    x1, y1 = int(min(w, cx + half) + 1), int(min(h, cy + half) + 1)
    return Stored(tr.t, tr.pts[MOUTH_68].copy(), tr.pts[STABLE].copy(),
                  gray[y0:y1, x0:x1].copy(), (x0, y0), tr.openness)


def align(stable: np.ndarray) -> np.ndarray:
    m = cv2.estimateAffinePartial2D(stable.astype(np.float32), REFERENCE, method=cv2.LMEDS)[0]
    if m is None:
        m = cv2.estimateAffinePartial2D(stable.astype(np.float32), REFERENCE)[0]
    return m


def cut(item: Stored, stable: np.ndarray, lip68: np.ndarray) -> np.ndarray:
    """One 96x96 patch, matching Auto-AVSR's warp + cut_patch."""
    m = align(stable)
    centre = m[:, :2] @ lip68.mean(0) + m[:, 2]
    x0 = float(np.clip(round(float(centre[0]) - SIDE / 2), 0, 256 - SIDE))
    y0 = float(np.clip(round(float(centre[1]) - SIDE / 2), 0, 256 - SIDE))
    m = m.copy()
    m[:, 2] += m[:, :2] @ np.array(item.origin, dtype=np.float64)   # roi coords -> frame coords
    m[:, 2] -= (x0, y0)
    return cv2.warpAffine(item.roi, m, (SIDE, SIDE), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def extract(items: list[Stored], start: float, end: float) -> np.ndarray | None:
    """Resample to 25 fps by timestamp and cut patches with the +/-6 frame landmark
    smoothing the model was trained with. Real timestamps matter: a dim room drops the
    MacBook camera below 25 fps, and mislabelled speed ruins recognition."""
    if not items or end <= start:
        return None
    ts = np.array([i.t for i in items])
    start = max(start, float(ts[0]))        # nothing was seen before the first stored frame
    n = int(math.floor((end - start) * FPS))
    if n < 1:
        return None
    grid = start + np.arange(n) / FPS
    right = np.clip(np.searchsorted(ts, grid), 0, len(ts) - 1)
    left = np.maximum(right - 1, 0)
    pick = np.where(np.abs(ts[left] - grid) <= np.abs(ts[right] - grid), left, right)
    lms = np.stack([np.concatenate([items[i].stable, items[i].lip68]) for i in pick])
    out = np.empty((n, SIDE, SIDE), dtype=np.uint8)
    for k in range(n):
        m = min(SMOOTH, k, n - 1 - k)
        s = lms[k - m:k + m + 1].mean(0)
        s = s + lms[k].mean(0) - s.mean(0)
        out[k] = cut(items[pick[k]], s[:8], s[8:])
    return out


class LivePreview:
    """Causal version of the crop, for the on-screen lip viewport only."""

    def __init__(self):
        self.hist: deque[np.ndarray] = deque(maxlen=SMOOTH + 1)

    def reset(self):
        self.hist.clear()

    def __call__(self, item: Stored) -> np.ndarray:
        now = np.concatenate([item.stable, item.lip68])
        self.hist.append(now)
        s = np.mean(self.hist, axis=0)
        s = s + now.mean(0) - s.mean(0)
        return cut(item, s[:8], s[8:])
