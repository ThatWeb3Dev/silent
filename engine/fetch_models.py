"""Download the pretrained weights (about 1.2 GB) from Hugging Face.

Files are pinned to exact commits, resumed if interrupted and size-checked. They are
loaded with weights_only=True, so a tampered file cannot run code.

    python fetch_models.py --dest "~/Library/Application Support/SILENT/models"
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.request

try:
    import truststore
    truststore.inject_into_ssl()      # use the certificates macOS trusts
except Exception:
    pass

VSR = "Amanvir/LRS3_V_WER19.1/resolve/c0b413f56b164565865a63f00774ee55a9738cc5"
LM = "Amanvir/lm_en_subword/resolve/f4e39b6d0904b2a900c53a2fff0377796c797bdc"
FILES = [
    (VSR, "model.json", "vsr/model.json", 5512),
    (LM, "model.json", "lm/model.json", 951),
    (LM, "model.pth", "lm/model.pth", 215076928),
    (VSR, "model.pth", "vsr/model.pth", 1001908942),
]
HOST = "https://huggingface.co"


def missing(dest: str) -> list[str]:
    return [rel for _, _, rel, size in FILES
            if not os.path.exists(p := os.path.join(dest, rel)) or os.path.getsize(p) != size]


def fetch(url: str, path: str, size: int, show) -> None:
    part = path + ".part"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if have > size:
        os.remove(part)
        have = 0
    if have < size:
        req = urllib.request.Request(url, headers={"User-Agent": "SILENT/1.0"})
        if have:
            req.add_header("Range", f"bytes={have}-")
        with urllib.request.urlopen(req, timeout=60) as r:
            if have and r.status != 206:
                have = 0
            with open(part, "ab" if have else "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
                    have += len(chunk)
                    show(have, size)
    if os.path.getsize(part) != size:
        raise OSError(f"{os.path.basename(path)} is {os.path.getsize(part)} bytes, expected {size}")
    os.replace(part, path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", required=True)
    ap.add_argument("--host", default=HOST)
    a = ap.parse_args()
    dest = os.path.expanduser(a.dest)
    todo = missing(dest)
    for repo, name, rel, size in FILES:
        if rel not in todo:
            continue
        last = [0.0]

        def show(done, total, rel=rel):
            if time.monotonic() - last[0] > 0.5 or done == total:
                last[0] = time.monotonic()
                print(f"\r  {rel:<16} {done / 1e6:8.1f} / {total / 1e6:.1f} MB", end="", flush=True)

        for attempt in range(5):
            try:
                fetch(f"{a.host}/{repo}/{name}", os.path.join(dest, rel), size, show)
                break
            except OSError as e:
                if attempt == 4:
                    print(f"\nCould not download {rel}: {e}\nRun the installer again to resume.", file=sys.stderr)
                    return 1
                time.sleep(2 * (attempt + 1))
        print()
    print("  Models ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
