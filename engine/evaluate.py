"""Measure recognition honestly: word error rate and speed with the real model.

Your own held-out calibration clips:
    python evaluate.py --mine
A video of someone talking (its sound is never read), with what was said:
    python evaluate.py --video clip.mp4 --text "what was said in it"
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import cv2

from segmenter import Segmenter
from vision import FaceTracker, store

SUPPORT = os.path.expanduser("~/Library/Application Support/SILENT")


def segments(path: str):
    """Sentences found in a video by the same tracking and detection the app uses."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    tracker, seg, n, faces, i = FaceTracker(), Segmenter(), 0, 0, 0
    out, t = [], 0.0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        t, i = i / fps, i + 1
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        tr = tracker(t, gray, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        n, faces = n + 1, faces + (tr is not None)
        out += seg.push(tr, store(tr, gray)) if tr else seg.no_face(t)
    if seg.seg:
        out += seg._finish(seg.last_face)
    tracker.close()
    return [e.request for e in out if e.kind == "request" and e.request.final], faces / max(1, n)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mine", action="store_true")
    ap.add_argument("--video")
    ap.add_argument("--text", default="")
    ap.add_argument("--pretrained", action="store_true", help="ignore your personal model")
    ap.add_argument("--device")
    a = ap.parse_args()
    from personalize import ClipStore, Personalizer
    from recognizer import Recognizer, wer
    data = os.path.join(SUPPORT, "personal")
    if a.mine:
        jobs = [(clip, text) for clip, text in ClipStore(os.path.join(data, "training")).load()[1]]
        if not jobs:
            print("No held-out clips yet. Finish calibration with clip saving turned on.")
            return 1
    elif a.video:
        found, rate = segments(a.video)
        print(f"Face tracked in {rate:.0%} of frames, {len(found)} sentence(s) found.")
        jobs = [(r.clip, None) for r in found]
    else:
        ap.print_help()
        return 1
    rec = Recognizer(os.path.join(SUPPORT, "models"), a.device)
    if not a.pretrained and Personalizer(rec, os.path.join(data, "adapter.pt")).load():
        print("Using your personal model.")
    errs = words = 0
    said = []
    t0 = time.perf_counter()
    for clip, text in jobs:
        res = rec.recognize(clip)
        said.append(res.text)
        print(f"  {len(clip) / 25:4.1f} s  {res.encode_ms + res.search_ms:6.0f} ms  {res.text}")
        if text:
            e, n = wer(text, res.text)
            errs, words = errs + e, words + n
            print(f"          should be: {text}")
    if a.video and a.text:
        errs, words = wer(a.text, " ".join(said))
    if words:
        print(f"Word error rate {errs / words:.1%} ({errs} errors in {words} words). "
              f"{time.perf_counter() - t0:.1f} s of computing on {rec.device.type}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
