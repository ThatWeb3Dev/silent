"""Run once by the installer on this Mac, with the real weights. Prints what works and how fast."""
from __future__ import annotations

import argparse
import os
import platform
import sys
import time

import cv2
import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    a = ap.parse_args()
    import mediapipe
    import torch
    print(f"  macOS {platform.mac_ver()[0] or 'n/a'}, Python {platform.python_version()}, "
          f"PyTorch {torch.__version__}, MediaPipe {mediapipe.__version__}")
    from vision import FaceTracker
    here = os.path.dirname(os.path.abspath(__file__))
    img = cv2.resize(cv2.imread(os.path.join(here, "tests", "assets", "face.png")), (1024, 1024))
    canvas = np.zeros((720, 1280, 3), np.uint8)
    canvas[:, 128:1152] = img[:720]
    gray, rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY), cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    tracker, times, tr = FaceTracker(), [], None
    for i in range(40):
        t0 = time.perf_counter()
        tr = tracker(i / 30, gray, rgb.copy())
        times.append(time.perf_counter() - t0)
    if tr is None:
        print("  FAILED: face tracking did not find the test face.")
        return 1
    print(f"  Face tracking: {len(tr.pts)} points, {1000 * float(np.median(times[5:])):.1f} ms per frame")

    from recognizer import Recognizer
    t0 = time.perf_counter()
    rec = Recognizer(a.models)
    print(f"  Lip-reading model: {rec.parameters / 1e6:.0f}M parameters on {rec.device.type}, "
          f"loaded in {time.perf_counter() - t0:.1f} s")
    if rec.device.type != "mps":
        print("  NOTE: the Apple GPU is not available, so reading will be slow.")
    rng = np.random.default_rng(0)
    for sec in (2, 4, 8):
        clip = rng.integers(90, 130, (25 * sec, 96, 96), dtype=np.uint8)
        rec.partial(clip), rec.recognize(clip)
        _, partial = rec.partial(clip)
        res = rec.recognize(clip)
        print(f"  {sec} s of video: live guess {partial:.0f} ms, encoder {res.encode_ms:.0f} ms, "
              f"search {res.search_ms:.0f} ms (noise input, so this is speed only)")
    print("  Self-test passed. This checks that the parts run. It does not measure accuracy.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
