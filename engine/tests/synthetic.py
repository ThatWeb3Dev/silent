"""A synthetic talking-head clip: a public-domain NASA portrait whose mouth is opened and
closed by warping. It exercises tracking, cropping and speech detection with real pixels.
It contains no real speech, so it says nothing about recognition accuracy."""
import os
import cv2
import numpy as np

FACE = os.path.join(os.path.dirname(__file__), "assets", "face.png")
W, H = 1280, 720


def frame(opening: float, dx: float = 0, dy: float = 0, angle: float = 0, light: float = 1.0) -> np.ndarray:
    """BGR frame. opening 0..1 drops the lower lip and jaw."""
    img = cv2.imread(FACE)
    h, w = img.shape[:2]
    cx, cy = 224, 148                       # mouth centre in the portrait
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    bump = np.exp(-(((x - cx) / 30) ** 2)) * np.exp(-(np.maximum(0, y - cy) / 40) ** 2) * (y > cy)
    src_y = y - opening * 10 * bump
    out = cv2.remap(img, x, np.where((y > cy) & (src_y < cy), cy, src_y).astype(np.float32), cv2.INTER_LINEAR)
    s = 2.2
    m = cv2.getRotationMatrix2D((224, 120), angle, s)
    m[:, 2] += (W / 2 - 224 + dx, H / 2 - 120 + dy)
    out = cv2.warpAffine(out, m, (W, H), borderMode=cv2.BORDER_REPLICATE)
    return np.clip(out * light, 0, 255).astype(np.uint8)


def nv12(bgr: np.ndarray) -> bytes:
    i420 = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420).reshape(-1)
    n = W * H
    uv = np.empty(n // 2, np.uint8)
    uv[0::2], uv[1::2] = i420[n:n + n // 4], i420[n + n // 4:]
    return i420[:n].tobytes() + uv.tobytes()


def talking(seconds: float, start: float, stop: float, fps: float = 30, sway: float = 0.0):
    """Yields (time, frame). The mouth moves only between start and stop."""
    for i in range(int(seconds * fps)):
        t = i / fps
        o = 0.5 - 0.5 * np.cos(2 * np.pi * 3.0 * (t - start)) if start <= t < stop else 0.0
        yield t, frame(o * (0.85 + 0.15 * np.sin(5 * t)), dx=sway * np.sin(2 * t), dy=sway * 0.4 * np.cos(1.4 * t))
