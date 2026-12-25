import json
import os
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
import correct as C
import synthetic as S
import vision as V
from protocol import HEAD
from segmenter import Segmenter

CONFIGS = os.path.join(HERE, "configs")


@pytest.fixture(scope="module")
def tracker():
    t = V.FaceTracker()
    yield t
    t.close()


def track(tracker, t, bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return tracker(t, gray, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), gray


# -- vision --------------------------------------------------------------------------------
def test_tracks_478_points_and_mouth_opening(tracker):
    for i in range(4):
        closed, _ = track(tracker, i, S.frame(0))
    for i in range(4):
        opened, _ = track(tracker, i, S.frame(1))
    assert closed.pts.shape == (478, 2)
    assert opened.openness > closed.openness + 0.05


def test_no_face(tracker):
    assert track(tracker, 0, np.full((720, 1280, 3), 90, np.uint8))[0] is None


def test_roll_is_measured(tracker):
    for i in range(6):
        a, _ = track(tracker, i, S.frame(0, angle=12))
    for i in range(6):
        b, _ = track(tracker, i, S.frame(0, angle=-12))
    assert abs(abs(a.roll - b.roll) - 24) < 4


def test_mouth_patch_is_stable_when_the_head_moves(tracker):
    """The same mouth must give nearly the same patch wherever the head is."""
    def patch(**kw):
        for i in range(8):
            tr, gray = track(tracker, i, S.frame(0.3, **kw))
        it = V.store(tr, gray)
        return V.cut(it, it.stable, it.lip68).astype(float)
    base, moved = patch(), patch(dx=150, dy=40, angle=8)
    assert np.corrcoef(base.ravel(), moved.ravel())[0, 1] > 0.95


def test_patch_matches_auto_avsr_reference():
    """Same landmarks in: our crop equals the authors' warp-then-cut, pixel for pixel."""
    rng = np.random.default_rng(1)
    gray = cv2.GaussianBlur(rng.integers(0, 255, (720, 1280), np.uint8), (0, 0), 3)
    ang, sc = 0.1, 2.3
    r = sc * np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    stable = (V.REFERENCE @ r.T + (330, 60)).astype(np.float32) + rng.normal(0, 1.5, (8, 2)).astype(np.float32)
    lips = (rng.normal(0, 8, (20, 2)) + (129.3, 157.8)) @ r.T + (330, 60)
    m = V.align(stable)
    face = cv2.warpAffine(gray, m, (256, 256), flags=cv2.INTER_LINEAR)          # authors: warp face,
    cx, cy = lips.mean(0) @ m[:, :2].T + m[:, 2]                                # then slice the mouth
    x0, y0 = int(round(cx - 48)), int(round(cy - 48))
    want = face[y0:y0 + 96, x0:x0 + 96]
    x, y = 250, 40
    item = V.Stored(0, lips, stable, gray[y:, x:].copy(), (x, y), 0)
    got = V.cut(item, stable, lips)
    assert np.abs(got.astype(int) - want.astype(int)).max() <= 2


@pytest.mark.parametrize("fps", [15, 24, 30, 60])
def test_resampling_keeps_real_time(fps):
    """Two seconds of video is 50 model frames at any camera frame rate."""
    lips = np.tile([129.3, 157.8], (20, 1))
    items = [V.Stored(i / fps, lips, V.REFERENCE.copy(), np.full((256, 256), int(100 * i / fps), np.uint8), (0, 0), 0)
             for i in range(2 * fps + 1)]
    clip = V.extract(items, 0, 2.0)
    assert len(clip) == 50
    expect = 100 * np.arange(50) / 25
    assert np.abs(clip.mean((1, 2)) - expect).max() < 100 / fps + 1


# -- speech detection ------------------------------------------------------------------------
def run_segmenter(tracker, frames, fps=30):
    seg, log = Segmenter(), []
    for t, bgr in frames:
        tr, gray = track(tracker, t, bgr)
        for e in (seg.push(tr, V.store(tr, gray)) if tr else seg.no_face(t)):
            log.append((t, e))
    return log


def test_detects_start_and_stop(tracker):
    log = run_segmenter(tracker, S.talking(5.5, 1.0, 3.5))
    starts = [t for t, e in log if e.kind == "start"]
    finals = [e.request for _, e in log if e.kind == "request" and e.request.final]
    assert len(starts) == 1 and 1.0 <= starts[0] < 1.5
    assert len(finals) == 1
    assert finals[0].start < 1.0 + 0.1 and 3.3 < finals[0].end < 4.3
    assert any(not e.request.final for _, e in log if e.kind == "request")


def test_head_movement_alone_is_not_speech(tracker):
    log = run_segmenter(tracker, S.talking(4, 99, 99, sway=40))
    assert not [e for _, e in log if e.kind == "request"]


def test_long_speech_is_split(tracker):
    log = run_segmenter(tracker, S.talking(17, 0.5, 14.5, fps=15))
    finals = [e.request for _, e in log if e.kind == "request" and e.request.final]
    assert len(finals) == 2
    assert abs(finals[0].end - finals[1].start) < 0.1


# -- text --------------------------------------------------------------------------------------
def test_readable_text():
    assert C.pretty("I'M ARYAN AND I THINK IT'S FINE", ["Aryan"]) == "I'm Aryan and I think it's fine"
    assert C.punctuate("What is the capital of Japan") == "What is the capital of Japan?"
    assert C.punctuate("The future is bright") == "The future is bright."


def test_language_model_cannot_rewrite_the_sentence():
    best, n = "I WANT TO BAT THE CAT", ["I WANT TO BAT THE CAT", "I WANT TO PAT THE CAT"]
    assert C.accept(best, "I WANT TO PAT THE CAT", n) == "I WANT TO PAT THE CAT"
    assert C.accept(best, "I WANT TO MAT THE CAT", n) == "I WANT TO MAT THE CAT"      # b/m look alike
    assert C.accept(best, "I WANT TO FEED THE CAT", n) is None                         # not what the lips showed
    assert C.accept(best, "SURE HERE IS THE SENTENCE", n) is None
    assert C.accept(best, "I WANT TO PAT", n) is None


# -- recogniser (random weights: checks the machinery, not accuracy) -------------------------------
@pytest.fixture(scope="module")
def rec():
    from recognizer import Recognizer
    import torch
    torch.manual_seed(0)
    return Recognizer(CONFIGS, "cpu", random_weights=True)


def test_model_size_matches_published(rec):
    assert abs(rec.parameters / 1e6 - 250.4) < 1.0


def test_agreement_and_alternatives():
    from recognizer import agreement
    out = agreement([(0.0, "I WANT TO PAT IT".split()), (-0.5, "I WANT TO BAT IT".split()), (-4, "I WANT PAT IT".split())])
    assert out[0][0] > 0.99 and out[3][0] < 0.7
    assert out[3][1][0][0] == "BAT"


def test_wer():
    from recognizer import wer
    assert wer("How are you doing today?", "HOW ARE YOU DOING TODAY") == (0, 5)
    assert wer("a b c", "a x c d") == (2, 3)


def test_fast_search_matches_espnet_reference(rec):
    """KV-cached decoder and language model steps give the same numbers as the original modules."""
    import torch
    from fast_step import FastDecoder, FastLM
    with torch.no_grad():
        enc = torch.randn(30, 768)
        toks = [rec.model.odim - 1, 17, 911, 2040]
        n = len(toks)
        ys = torch.tensor([toks])
        mask = torch.tril(torch.ones(n, n, dtype=torch.bool)).unsqueeze(0)
        full = rec.model.decoder(ys, mask, enc.unsqueeze(0), None)[0][0].log_softmax(-1)
        fd, cache = FastDecoder(rec.model.decoder), None
        fd.start(enc)
        for i, tok in enumerate(toks):
            step, cache = fd.step(torch.tensor([tok]), i, cache)
            assert torch.allclose(step[0], full[i], atol=1e-3)
        lm, state, cache = FastLM(rec.lm), None, None
        for i, tok in enumerate(toks):
            step, cache = lm.step(torch.tensor([tok]), cache)
            want, state = rec.lm.score(ys[0, :i + 1], state, enc)
            assert torch.allclose(step[0], want, atol=1e-3)


def test_vocabulary_bias():
    from fast_beam import HotwordBias
    b = HotwordBias([[5, 6, 7]], bonus=1.0)
    assert b.adjustments([0])[1] == {5: 1.0}
    other, adj = b.adjustments([0, 5])
    assert other == -1.0 and adj[6] == 1.0 and adj[5] == 0.0
    assert b.adjustments([0, 5, 6, 7])[0] == 0.0           # finished phrase keeps its bonus


def test_training_learns_and_restores(rec, tmp_path):
    """LoRA on a tiny stand-in network: loss falls, rejection and forgetting restore weights."""
    import torch
    from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
    from argparse import Namespace
    from personalize import ClipStore, Personalizer
    conf = json.load(open(os.path.join(CONFIGS, "vsr", "model.json")))
    conf.update(adim=64, aheads=2, eunits=64, elayers=2, dunits=64, dlayers=1, ddim=64, dheads=2)
    big, rec.model = rec.model, None
    try:
        torch.manual_seed(0)
        # The real frontend outputs 512 features and is projected to adim, so it works at any size.
        rec.model = E2E(len(rec.tokens), Namespace(**conf)).eval()
        store = ClipStore(str(tmp_path / "training"))
        rng = np.random.default_rng(0)
        for i in range(15):
            store.add(rng.integers(0, 255, (30, 96, 96), np.uint8), "HELLO WORLD", "calibration")
        train, val = store.load()
        assert (len(train), len(val)) == (12, 3)
        before = {k: v.clone() for k, v in rec.model.state_dict().items()}
        p = Personalizer(rec, str(tmp_path / "adapter.pt"))
        rep = p.train(train, val, epochs=6, lr=2e-2)
        assert rep["val_loss_after"] < rep["val_loss_before"]
        assert rep["held_out_words"] == 6
        assert set(rec.model.state_dict()) == set(before)             # wrappers removed
        p.forget()
        after = rec.model.state_dict()
        assert all(torch.allclose(before[k].float(), after[k].float(), atol=1e-4) for k in before)
        assert store.clear() == 15 and store.entries() == []
    finally:
        rec.model = big


# -- the whole engine as the app runs it ---------------------------------------------------------------
class App:
    """Speaks the same byte protocol as the Mac app."""

    def __init__(self, data):
        self.p = subprocess.Popen(
            [sys.executable, os.path.join(HERE, "..", "server.py"), "--data", data, "--models", CONFIGS,
             "--device", "cpu", "--random-weights"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        import queue
        import threading
        self.q = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        while len(h := self.p.stdout.read(8)) == 8:
            n, m = HEAD.unpack(h)
            head = json.loads(self.p.stdout.read(n))
            self.q.put((head, self.p.stdout.read(m)))

    def send(self, payload=b"", **head):
        b = json.dumps(head).encode()
        self.p.stdin.write(HEAD.pack(len(b), len(payload)) + b + payload)
        self.p.stdin.flush()

    def until(self, kind, timeout=240):
        seen, end = [], time.time() + timeout
        while time.time() < end:
            m = self.q.get(timeout=max(0.1, end - time.time()))
            seen.append(m)
            if m[0]["type"] == "error":
                raise AssertionError(m[0])
            if m[0]["type"] == kind:
                return m, seen
        raise TimeoutError(kind)


def test_engine_end_to_end(tmp_path):
    app = App(str(tmp_path))
    try:
        (ready, _), seen = app.until("ready")
        stages = [(m["name"], m["state"]) for m, _ in seen if m["type"] == "stage"]
        assert ("landmarks", "done") in stages and ("model", "done") in stages
        assert ready["model"] == "TEST WEIGHTS"

        app.send(type="config", learning=True, diagnostics=True, vocabulary=["Aryan"])
        # Speech is detected and decoded from pixels alone.
        for i, (t, f) in enumerate(S.talking(5.0, 1.0, 3.0, fps=25)):
            app.send(S.nv12(f), type="frame", id=i, t=t, w=S.W, h=S.H)
            app.until("track") if i % 1 == 0 else None
        (final, clip), _ = app.until("final")
        assert final["frames"] * 96 * 96 == len(clip)
        assert final["encode_ms"] > 0 and all(0 <= w["c"] <= 1 for w in final["words"])

        # A correction is saved as a mouth clip, and only a mouth clip.
        app.send(type="correction", seg=final["seg"], text="Hello Aryan")
        assert app.until("corrected")[0][0]["saved"] is True
        files = os.listdir(tmp_path / "training")
        assert len(files) == 2

        # A calibration take.
        app.send(type="take_begin", text="How are you")
        for i, (t, f) in enumerate(S.talking(3.0, 0.3, 2.6, fps=25)):
            app.send(S.nv12(f), type="frame", id=1000 + i, t=10 + t, w=S.W, h=S.H)
            app.until("track")
        app.send(type="take_end")
        take = app.until("take")[0][0]
        assert take["ok"] and take["clips"] == 2 and take["profile"]["words_per_second"] > 0
        assert app.until("take_read")[0][0]["words"] == 3

        app.send(type="forget")
        assert app.until("forgotten")[0][0]["removed"] == 2
        assert not [f for _, _, fs in os.walk(tmp_path) for f in fs]
        app.p.stdin.close()
        assert app.p.wait(15) == 0                                   # quits with the app
    finally:
        app.p.kill()


def test_no_audio_anywhere():
    """No module may import an audio library or open a microphone."""
    root = os.path.join(HERE, "..")
    bad = ("pyaudio", "sounddevice", "torchaudio", "speech_recognition", "whisper", "coreaudio")
    for d, _, fs in os.walk(root):
        for f in fs:
            if f.endswith(".py") and f != os.path.basename(__file__):
                src = open(os.path.join(d, f), encoding="utf-8").read()
                for b in bad:
                    assert f"import {b}" not in src and f"from {b}" not in src, (f, b)
