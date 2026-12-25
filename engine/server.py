"""SILENT engine: camera frames in, tracking and recognised text out.

Threads: main reads messages; "vision" tracks the newest frame; "infer" runs the
lip-reading model. Frames live in memory only and are dropped once decoded, unless the
user has turned Learning Mode on, in which case 96x96 mouth clips are saved locally.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import resource
import sys
import threading
import time
import traceback
from collections import OrderedDict, deque

import numpy as np

from protocol import Channel


def finite(x) -> float:
    x = float(x)
    return x if math.isfinite(x) else 0.0


class Engine:
    def __init__(self, ch: Channel, data: str, models: str, device: str | None, random_weights: bool):
        self.ch, self.data, self.models = ch, data, models
        self.device, self.random_weights = device, random_weights
        self.frame: tuple[dict, bytes] | None = None
        self.frame_ready = threading.Condition()
        self.jobs: queue.PriorityQueue = queue.PriorityQueue()
        self.order = 0
        self.latest_partial = 0
        self.stop = threading.Event()
        self.rec = self.person = None
        self.busy = False                       # training or loading
        self.config = dict(learning=False, diagnostics=False, ollama="", vocabulary=[], hangover=0.8)
        self.recent: OrderedDict[int, np.ndarray] = OrderedDict()   # for corrections
        self.context: deque[str] = deque(maxlen=4)
        self.context_time = 0.0
        self.vision_ms: deque[float] = deque(maxlen=60)
        self.commands: queue.Queue = queue.Queue()                  # handled on the vision thread
        self.take: dict | None = None
        self.rest: list[float] | None = None
        self.profile_path = os.path.join(data, "profile.json")
        self.profile = self._read_profile()

    # -- small helpers -----------------------------------------------------------------
    def say(self, kind: str, payload: bytes = b"", **kw) -> None:
        try:
            self.ch.send(dict(type=kind, **kw), payload)
        except (BrokenPipeError, OSError, ValueError) as e:
            if isinstance(e, ValueError):
                traceback.print_exc()
            else:
                self.stop.set()

    def stage(self, name: str, state: str, detail: str = "", ms: float = 0) -> None:
        self.say("stage", name=name, state=state, detail=detail, ms=round(ms, 1))

    def _read_profile(self) -> dict:
        try:
            with open(self.profile_path, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    def _write_profile(self) -> None:
        os.makedirs(self.data, exist_ok=True)
        with open(self.profile_path, "w", encoding="utf-8") as f:
            json.dump(self.profile, f, indent=1)

    def submit(self, priority: int, fn, *args) -> None:
        self.order += 1
        self.jobs.put((priority, self.order, fn, args))

    # -- threads -----------------------------------------------------------------------
    def run(self) -> None:
        for fn in (self._vision, self._infer, self._metrics):
            threading.Thread(target=self._guard, args=(fn,), daemon=True, name=fn.__name__).start()
        while not self.stop.is_set():
            msg = self.ch.receive()
            if msg is None:                     # the app quit
                break
            head, payload = msg
            if head["type"] == "frame":
                with self.frame_ready:
                    dropped = self.frame
                    self.frame = msg
                    self.frame_ready.notify()
                if dropped:
                    self.say("skipped", id=dropped[0]["id"])
            else:
                try:
                    self._message(head)
                except Exception as e:
                    traceback.print_exc()
                    self.say("error", message=f"{head.get('type')}: {e}")
        self.stop.set()

    def _guard(self, fn) -> None:
        try:
            fn()
        except Exception as e:
            traceback.print_exc()
            self.say("error", fatal=True, message=f"{fn.__name__.strip('_')}: {e}")

    def _metrics(self) -> None:
        scale = 1 if sys.platform == "darwin" else 1024
        while not self.stop.wait(1.0):
            gpu = 0.0
            if self.rec is not None and self.rec.device.type == "mps":
                import torch
                gpu = torch.mps.current_allocated_memory() / 1e6
            self.say("metrics", vision_ms=finite(np.mean(self.vision_ms)) if self.vision_ms else 0.0,
                     peak_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale / 1e6,
                     gpu_mb=gpu, queue=self.jobs.qsize())

    # -- vision ------------------------------------------------------------------------
    def _vision(self) -> None:
        t0 = time.perf_counter()
        self.stage("landmarks", "running", "MediaPipe Face Mesh")
        import cv2
        import vision as V
        from segmenter import Segmenter
        tracker = V.FaceTracker()
        tracker(0.0, np.zeros((360, 640), np.uint8), np.zeros((360, 640, 3), np.uint8))   # build the graph now
        self.stage("landmarks", "done", "478-point face mesh", (time.perf_counter() - t0) * 1e3)
        self.seg = Segmenter(hangover=self.config["hangover"])
        self.seg.threshold = self.profile.get("threshold", self.seg.threshold)
        live = V.LivePreview()

        while not self.stop.is_set():
            with self.frame_ready:
                if self.frame is None:
                    self.frame_ready.wait(0.1)
                msg, self.frame = self.frame, None
            while not self.commands.empty():
                self.commands.get()()
            if msg is None:
                continue
            head, buf = msg
            t0 = time.perf_counter()
            w, h, t = head["w"], head["h"], head["t"]
            if len(buf) != w * h * 3 // 2:
                self.say("error", message="bad frame size")
                continue
            nv12 = np.frombuffer(buf, np.uint8)
            gray = nv12[:w * h].reshape(h, w)
            rgb = cv2.cvtColorTwoPlane(gray, nv12[w * h:].reshape(h // 2, w // 2, 2), cv2.COLOR_YUV2RGB_NV12)
            tr = tracker(t, gray, rgb)
            if tr is None:
                live.reset()
                events = self.seg.no_face(t)
                ms = (time.perf_counter() - t0) * 1e3
                self.vision_ms.append(ms)
                self.say("track", id=head["id"], t=t, face=False, ms=ms)
            else:
                item = V.store(tr, gray)
                patch = live(item)
                events = self.seg.push(tr, item)
                if self.rest is not None:
                    self.rest.append(self.seg.motion)
                if self.take is not None:
                    self.take["motion"].append(self.seg.motion)
                    self.take["open"].append(tr.openness)
                    self.take["width"].append(tr.width)
                    self.take["light"].append(V.lighting_score(tr))
                ms = (time.perf_counter() - t0) * 1e3
                self.vision_ms.append(ms)
                self.say("track", tr.pts.astype("<f4").tobytes() + patch.tobytes(),
                         id=head["id"], t=t, face=True, ms=ms, points=len(tr.pts), openness=finite(tr.openness),
                         width=finite(tr.width), jaw=finite(tr.jaw), motion=finite(self.seg.motion),
                         threshold=self.seg.threshold, speaking=self.seg.speaking, yaw=finite(tr.yaw),
                         pitch=finite(tr.pitch), roll=finite(tr.roll), light=V.lighting_score(tr),
                         luma=finite(tr.luma), iod=finite(tr.iod))
            self._handle(events)
        tracker.close()

    def _handle(self, events) -> None:
        for e in events:
            if e.kind == "start":
                self.say("speech", seg=e.seg, state="start")
            elif e.kind == "drop":
                self.say("speech", seg=e.seg, state="drop", reason=e.reason)
            elif self.rec is None or self.busy:
                if e.request.final:
                    self.say("speech", seg=e.seg, state="drop", reason="model busy")
            elif e.request.final:
                self.say("speech", seg=e.seg, state="end")
                self.latest_partial = 0
                self.submit(0, self._final, e.request, time.perf_counter())
            else:
                self.latest_partial += 1
                self.submit(1, self._partial, e.request, self.latest_partial)

    # -- inference ---------------------------------------------------------------------
    def _infer(self) -> None:
        t0 = time.perf_counter()
        self.stage("engine", "running", "PyTorch")
        import torch
        from personalize import ClipStore, Personalizer
        from recognizer import Recognizer, pick_device
        dev = pick_device(self.device)
        self.stage("engine", "done", f"PyTorch {torch.__version__.split('+')[0]} on {dev.type.upper()}",
                   (time.perf_counter() - t0) * 1e3)
        self.store = ClipStore(os.path.join(self.data, "training"))
        t0 = time.perf_counter()
        self.stage("model", "running", "Auto-AVSR LRS3")
        try:
            rec = Recognizer(self.models, self.device, self.random_weights)
            rec.set_vocabulary(self.config["vocabulary"])
            person = Personalizer(rec, os.path.join(self.data, "adapter.pt"))
            personal = person.load()
            noise = np.random.default_rng(0).integers(90, 130, (50, 96, 96), dtype=np.uint8)
            rec.partial(noise)                  # compile GPU kernels before the first real sentence
            rec.recognize(noise)
        except FileNotFoundError as e:
            self.stage("model", "failed", "Model files are missing. Run the installer again.")
            self.say("error", fatal=True, message=f"Model files are missing: {e.filename}")
            return
        except Exception as e:
            self.stage("model", "failed", str(e)[:200])
            raise
        self.rec, self.person = rec, person
        self.stage("model", "done", f"{rec.parameters / 1e6:.0f}M parameters", (time.perf_counter() - t0) * 1e3)
        self.say("ready", device=dev.type, model="TEST WEIGHTS" if self.random_weights else "Auto-AVSR LRS3",
                 parameters=rec.parameters, personal=personal, **self._status())
        while not self.stop.is_set():
            try:
                _, _, fn, args = self.jobs.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                fn(*args)
            except Exception as e:
                traceback.print_exc()
                self.say("error", message=f"{fn.__name__.strip('_')}: {e}")

    def _partial(self, req, stamp: int) -> None:
        if stamp != self.latest_partial:        # a newer guess, or the final, is already queued
            return
        from correct import pretty
        words, ms = self.rec.partial(req.clip)
        # Leave the machine room to breathe: never spend more than ~half the time on live guesses.
        self.seg.partial_every = max(0.5, 2.0 * ms / 1e3)
        text = pretty(" ".join(w.text for w in words), self.config["vocabulary"]).split()
        self.say("partial", seg=req.seg, ms=ms, words=[
            dict(w=t, c=finite(w.conf)) for t, w in zip(text, words)])

    def _final(self, req, queued: float) -> None:
        import correct as C
        res = self.rec.recognize(req.clip)
        now = time.monotonic()
        if now - self.context_time > 120:
            self.context.clear()
        raw = res.text
        words = [(w.text, w.conf, w.alts) for w in res.words]
        fix_ms, corrected = 0.0, False
        if self.config["ollama"] and len(words) >= 3:
            t0 = time.perf_counter()
            fixed = C.correct(raw, [n for n, _ in res.nbest], list(self.context), self.config["ollama"])
            fix_ms = (time.perf_counter() - t0) * 1e3
            if fixed:
                corrected = True
                words = [(n, c, a) if n == w else (n, min(c, 0.5), [(w, c)] + a)
                         for n, (w, c, a) in zip(fixed.split(), words)]
        vocab = self.config["vocabulary"]
        shown = C.pretty(" ".join(w for w, _, _ in words), vocab).split()
        end = C.punctuate(" ".join(shown))[-1:] if shown else ""
        self.recent[req.seg] = req.clip
        while len(self.recent) > 20:
            self.recent.popitem(last=False)
        if shown:
            self.context.append(" ".join(shown))
            self.context_time = now
        diag = self.config["diagnostics"]
        self.say("final", req.clip.tobytes() if diag else b"", seg=req.seg, raw=raw, end=end, corrected=corrected,
                 confidence=res.confidence, frames=len(req.clip), duration=req.end - req.start,
                 encode_ms=res.encode_ms, search_ms=res.search_ms, correct_ms=fix_ms,
                 total_ms=(time.perf_counter() - queued) * 1e3,
                 words=[dict(w=s, c=finite(c), alts=[C.pretty(x, vocab).lower() if x != "I" else x for x, _ in a])
                        for s, (_, c, a) in zip(shown, words)],
                 nbest=[dict(text=t, score=finite(s)) for t, s in res.nbest])

    # -- calibration and learning --------------------------------------------------------
    def _status(self) -> dict:
        e = self.store.entries()
        return dict(clips=len(e), held_out=sum(x["held_out"] for x in e), profile=self.profile,
                    report=self.person.active["report"] if self.person and self.person.active else None)

    def _begin_take(self, text: str) -> None:
        self.take = dict(text=text, motion=[], open=[], width=[], light=[], t0=time.monotonic())
        self._handle([e for e in self.seg.begin_manual(self.seg.last_face) if e.kind == "drop"])

    def _end_take(self) -> None:
        take, self.take = self.take, None
        clip = self.seg.end_manual(self.seg.last_face)
        if take is None:
            return
        words = len(take["text"].split())
        problem = ""
        if clip is None or len(clip) < 8 + 3 * words:
            problem = "That was too quick, or your face left the frame."
        elif np.max(take["motion"], initial=0) < 0.007:
            problem = "I barely saw your lips move."
        if problem:
            self.say("take", ok=False, problem=problem)
            return
        speaking = [m for m in take["motion"] if m > 0.005]
        self.profile.setdefault("takes", []).append(dict(
            seconds=len(clip) / 25, words=words, motion=finite(np.percentile(speaking, 30)) if speaking else 0.0,
            open_mean=finite(np.mean(take["open"])), open_max=finite(np.max(take["open"])),
            width=finite(np.mean(take["width"])), light=finite(np.mean(take["light"]))))
        self._summarise()
        if self.config["learning"]:
            self.store.add(clip, take["text"], "calibration")
        self.say("take", ok=True, frames=len(clip), light=finite(np.mean(take["light"])), **self._status())
        if self.rec is not None and not self.busy:
            self.submit(2, self._read_take, clip, take["text"])

    def _read_take(self, clip, text) -> None:
        """What the current model makes of the take: an honest running score."""
        from correct import pretty
        from recognizer import wer
        res = self.rec.recognize(clip)
        errs, n = wer(text, res.text)
        self.say("take_read", text=text, read=pretty(res.text), errors=errs, words=n)

    def _summarise(self) -> None:
        takes = self.profile.get("takes", [])[-60:]
        self.profile["takes"] = takes
        if takes:
            self.profile.update(
                words_per_second=finite(sum(t["words"] for t in takes) / sum(t["seconds"] for t in takes)),
                mouth_open_mean=finite(np.mean([t["open_mean"] for t in takes])),
                mouth_open_max=finite(np.max([t["open_max"] for t in takes])),
                mouth_width=finite(np.mean([t["width"] for t in takes])),
                speaking_motion=finite(np.median([t["motion"] for t in takes])))
        rest, speak = self.profile.get("rest_motion"), self.profile.get("speaking_motion")
        if rest and speak and speak > rest:
            self.profile["threshold"] = self.seg.threshold = float(np.clip(math.sqrt(rest * speak), 0.006, 0.05))
        self._write_profile()

    def _end_rest(self) -> None:
        rest, self.rest = self.rest, None
        if not rest or len(rest) < 20:
            self.say("rest", ok=False)
            return
        self.profile["rest_motion"] = finite(np.percentile(rest, 95))
        self._summarise()
        self.say("rest", ok=True, motion=self.profile["rest_motion"])

    def _train(self) -> None:
        self.busy = True
        last = [0.0]

        def progress(**kw):
            if kw["phase"] != "training" or time.monotonic() - last[0] > 0.3:
                last[0] = time.monotonic()
                self.say("training", **kw)
        try:
            report = self.person.train(*self.store.load(), on_progress=progress)
            self.say("trained", ok=True, result=report, **self._status())
        except (ValueError, InterruptedError) as e:
            self.say("trained", ok=False, message=str(e), **self._status())
        except Exception as e:
            traceback.print_exc()
            self.say("trained", ok=False, message=f"Training failed: {e}", **self._status())
        finally:
            self.busy = False

    # -- messages ------------------------------------------------------------------------
    def _message(self, m: dict) -> None:
        kind = m["type"]
        on_vision = self.commands.put
        if kind == "config":
            self.config.update({k: v for k, v in m.items() if k in self.config})
            on_vision(lambda: setattr(self.seg, "hangover", float(self.config["hangover"])))
            if self.rec:
                self.submit(0, self.rec.set_vocabulary, self.config["vocabulary"])
        elif kind == "pause":
            on_vision(lambda: self._handle(self.seg.reset()))
        elif kind == "take_begin":
            on_vision(lambda: self._begin_take(m["text"]))
        elif kind == "take_end":
            on_vision(self._end_take)
        elif kind == "take_cancel":
            on_vision(lambda: (setattr(self, "take", None), self.seg.end_manual(self.seg.last_face)))
        elif kind == "rest_begin":
            on_vision(lambda: setattr(self, "rest", []))
        elif kind == "rest_end":
            on_vision(self._end_rest)
        elif kind == "correction":
            clip = self.recent.get(m["seg"])
            saved = bool(self.config["learning"] and clip is not None and m["text"].strip())
            if saved:
                self.store.add(clip, m["text"], "correction")
            self.say("corrected", seg=m["seg"], saved=saved, **(self._status() if self.rec else {}))
        elif kind == "train":
            if self.rec is None or self.busy:
                self.say("trained", ok=False, message="The model is busy.")
            else:
                self.busy = True
                self.submit(3, self._train)
        elif kind == "train_cancel":
            if self.person:
                self.person.cancel.set()
        elif kind == "forget":
            self._forget()
        elif kind == "ollama_list":
            from correct import models
            self.say("ollama", models=models())
        else:
            self.say("error", message=f"unknown message {kind}")

    def _forget(self) -> None:
        """Delete every personal file: clips, adapter, profile."""
        if self.rec is None:
            raise RuntimeError("The model is still loading.")
        self.person.cancel.set()

        def go():
            n = self.store.clear()
            self.person.forget()
            self.recent.clear()
            self.context.clear()
            self.profile = {}
            if os.path.exists(self.profile_path):
                os.remove(self.profile_path)
            self.commands.put(lambda: setattr(self.seg, "threshold", 0.009))
            self.say("forgotten", removed=n, **self._status())
        self.submit(0, go)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--device")
    ap.add_argument("--random-weights", action="store_true", help="tests only: output is meaningless")
    a = ap.parse_args()
    # Anything Metal lacks falls back to the CPU instead of failing.
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    Engine(Channel.stdio(), os.path.expanduser(a.data), os.path.expanduser(a.models), a.device,
           a.random_weights).run()
    os._exit(0)


if __name__ == "__main__":
    main()
