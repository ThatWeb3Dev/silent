"""Teach the recogniser one person's silent lips.

Low-rank adapters (LoRA) are trained on the attention layers of the pretrained model,
using mouth clips the user recorded with known text. About one clip in five is never
trained on; it measures word error rate before and after, and the new adapter is kept
only if it reads those held-out clips better.

BatchNorm stays frozen: updating its statistics from single clips ruins the model.
"""

from __future__ import annotations

import json
import math
import os
import random
import threading
import time
import uuid

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from recognizer import CROP, MEAN, STD, DecodeConfig, Recognizer, wer

RANK, ALPHA = 8, 16.0
TARGETS = ("linear_q", "linear_v", "linear_out")
CTC = 0.3
MAX_FRAMES = 25 * 9
DECODE_OPTIONS = [(0.1, 0.3), (0.3, 0.2)]      # (ctc weight, language-model weight)


class LoRA(nn.Module):
    def __init__(self, base: nn.Linear):
        super().__init__()
        self.base = base
        w = base.weight
        self.a = nn.Parameter(torch.empty(RANK, base.in_features, device=w.device, dtype=w.dtype))
        self.b = nn.Parameter(torch.zeros(base.out_features, RANK, device=w.device, dtype=w.dtype))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + (F.dropout(x, 0.05, self.training) @ self.a.t()) @ self.b.t() * (ALPHA / RANK)


# -- clip store ----------------------------------------------------------------------------
class ClipStore:
    """Consented training clips: 96x96 mouth patches and their text. Never whole faces."""

    def __init__(self, folder: str):
        self.folder = folder
        self.manifest = os.path.join(folder, "manifest.json")

    def entries(self) -> list[dict]:
        try:
            with open(self.manifest, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return []

    def _write(self, entries: list[dict]) -> None:
        os.makedirs(self.folder, exist_ok=True)
        tmp = self.manifest + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(entries, f, indent=1)
        os.replace(tmp, self.manifest)

    def add(self, clip: np.ndarray, text: str, source: str) -> dict:
        entries = self.entries()
        e = dict(id=uuid.uuid4().hex[:12], text=text, source=source, frames=len(clip),
                 created=time.time(), held_out=len(entries) % 5 == 4)
        os.makedirs(self.folder, exist_ok=True)
        np.savez_compressed(os.path.join(self.folder, e["id"] + ".npz"), clip=clip)
        self._write(entries + [e])
        return e

    def load(self) -> tuple[list[tuple[np.ndarray, str]], list[tuple[np.ndarray, str]]]:
        train, val = [], []
        for e in self.entries():
            try:
                with np.load(os.path.join(self.folder, e["id"] + ".npz")) as z:
                    (val if e["held_out"] else train).append((z["clip"], e["text"]))
            except (OSError, KeyError, ValueError):
                continue
        return train, val

    def clear(self) -> int:
        n = 0
        if os.path.isdir(self.folder):
            for f in os.listdir(self.folder):
                if f.endswith((".npz", ".json", ".tmp")):
                    os.remove(os.path.join(self.folder, f))
                    n += f.endswith(".npz")
        return n


# -- adapters ------------------------------------------------------------------------------
def _inject(model: nn.Module) -> dict[str, LoRA]:
    for p in model.parameters():
        p.requires_grad_(False)
    out = {}
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and name.endswith(TARGETS):
            parent, _, attr = name.rpartition(".")
            wrapped = LoRA(mod)
            setattr(model.get_submodule(parent), attr, wrapped)
            out[name] = wrapped
    return out


def _remove(model: nn.Module, layers: dict[str, LoRA]) -> None:
    for name, layer in layers.items():
        parent, _, attr = name.rpartition(".")
        setattr(model.get_submodule(parent), attr, layer.base)


def _state(layers: dict[str, LoRA]) -> dict[str, torch.Tensor]:
    return {f"{n}.{k}": getattr(l, k).detach().cpu().clone() for n, l in layers.items() for k in ("a", "b")}


@torch.no_grad()
def _load(layers: dict[str, LoRA], state: dict[str, torch.Tensor] | None) -> None:
    for n, l in layers.items():
        if state is None:
            nn.init.kaiming_uniform_(l.a, a=math.sqrt(5))
            l.b.zero_()
        else:
            l.a.copy_(state[f"{n}.a"])
            l.b.copy_(state[f"{n}.b"])


class Personalizer:
    def __init__(self, rec: Recognizer, path: str):
        self.rec, self.path = rec, path
        self.active: dict | None = None      # {"lora", "decode", "report"} merged into the weights
        self.cancel = threading.Event()

    @torch.no_grad()
    def _merge(self, state: dict[str, torch.Tensor], sign: float) -> None:
        for name in {k.rpartition(".")[0] for k in state}:
            w = self.rec.model.get_submodule(name).weight
            w += sign * (ALPHA / RANK) * (state[f"{name}.b"].to(w) @ state[f"{name}.a"].to(w))

    def activate(self, saved: dict | None) -> None:
        if self.active:
            self._merge(self.active["lora"], -1)
        self.active = saved
        if saved:
            self._merge(saved["lora"], +1)
            self.rec.cfg.ctc_weight, self.rec.cfg.lm_weight = saved["decode"]
        else:
            d = DecodeConfig()
            self.rec.cfg.ctc_weight, self.rec.cfg.lm_weight = d.ctc_weight, d.lm_weight

    def load(self) -> bool:
        if not os.path.exists(self.path):
            return False
        self.activate(torch.load(self.path, map_location="cpu", weights_only=True))
        return True

    def forget(self) -> None:
        self.activate(None)
        if os.path.exists(self.path):
            os.remove(self.path)

    # -- training --------------------------------------------------------------------------
    def _loss(self, clip: np.ndarray, text: str, augment: bool) -> torch.Tensor:
        m, dev = self.rec.model, self.rec.device
        ids = self.rec.encode_text(text)
        x = _tensor(clip, augment).to(dev)
        enc, _ = m.encoder(x, None)
        # CTC runs on the CPU because PyTorch has no reliable Metal kernel for it.
        logp = m.ctc.ctc_lo(enc).log_softmax(-1).transpose(0, 1).float().cpu()
        ctc = F.ctc_loss(logp, torch.tensor([ids]), torch.tensor([logp.size(0)]), torch.tensor([len(ids)]),
                         blank=0, reduction="sum", zero_infinity=True) / len(ids)
        eos = m.odim - 1
        ys = torch.tensor([[eos] + ids], device=dev)
        n = ys.size(1)
        mask = torch.tril(torch.ones(n, n, dtype=torch.bool, device=dev)).unsqueeze(0)
        logits, _ = m.decoder(ys, mask, enc, None)
        att = F.cross_entropy(logits[0], torch.tensor(ids + [eos], device=dev), label_smoothing=0.1)
        return CTC * ctc.to(dev) + (1 - CTC) * att

    @torch.no_grad()
    def _val_loss(self, val) -> float:
        self.rec.model.eval()
        return float(np.mean([self._loss(c, t, False).item() for c, t in val]))

    def _wer(self, val, options) -> tuple[float, tuple[float, float]]:
        self.rec.model.eval()
        hot, self.rec.hotwords = self.rec.hotwords, []
        old = (self.rec.cfg.ctc_weight, self.rec.cfg.lm_weight)
        best = None
        try:
            for opt in options:
                self.rec.cfg.ctc_weight, self.rec.cfg.lm_weight = opt
                errs = words = 0
                for clip, text in val:
                    e, n = wer(text, self.rec.recognize(clip).text)
                    errs, words = errs + e, words + n
                score = errs / max(1, words)
                if best is None or score < best[0]:
                    best = (score, opt)
        finally:
            self.rec.hotwords = hot
            self.rec.cfg.ctc_weight, self.rec.cfg.lm_weight = old
        return best

    def train(self, train, val, epochs: int = 20, patience: int = 5, lr: float = 3e-4,
              accum: int = 4, on_progress=None) -> dict:
        """Train from the pretrained weights on every clip so far. Restores the previous
        state on any error or cancellation."""
        self.cancel.clear()
        fits = lambda d: [(c, t) for c, t in d if len(c) <= MAX_FRAMES and self.rec.encode_text(t)
                          and len(c) > len(self.rec.encode_text(t))]
        train, val = fits(train), fits(val)
        if len(train) < 8 or len(val) < 2:
            raise ValueError(f"Need at least 10 usable clips, 2 of them held out. "
                             f"Have {len(train)} to train on and {len(val)} held out.")
        previous, model, t0 = self.active, self.rec.model, time.perf_counter()
        self.activate(None)
        layers = _inject(model)
        params = [p for l in layers.values() for p in (l.a, l.b)]
        tell = on_progress or (lambda **k: None)
        chosen = previous
        try:
            tell(phase="baseline", step=0, total=epochs)
            base_wer, _ = self._wer(val, DECODE_OPTIONS[:1])
            base_loss = self._val_loss(val)
            prev_wer = None
            if previous:
                _load(layers, previous["lora"])
                prev_wer, _ = self._wer(val, [tuple(previous["decode"])])
                _load(layers, None)

            opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
            best_loss, best_state, stale, history = base_loss, None, 0, []
            for epoch in range(epochs):
                model.train()
                for m in model.modules():
                    if isinstance(m, nn.modules.batchnorm._BatchNorm):
                        m.eval()
                order = random.sample(range(len(train)), len(train))
                total = 0.0
                for k, i in enumerate(order):
                    if self.cancel.is_set():
                        raise InterruptedError("Training cancelled.")
                    loss = self._loss(*train[i], True)
                    if torch.isfinite(loss):
                        (loss / accum).backward()
                        total += loss.item()
                    if (k + 1) % accum == 0 or k + 1 == len(order):
                        nn.utils.clip_grad_norm_(params, 1.0)
                        opt.step()
                        opt.zero_grad(set_to_none=True)
                    tell(phase="training", step=epoch * len(order) + k + 1, total=epochs * len(order))
                v = self._val_loss(val)
                history.append(dict(epoch=epoch + 1, train=total / len(order), val=v))
                if v < best_loss - 1e-4:
                    best_loss, best_state, stale = v, _state(layers), 0
                else:
                    stale += 1
                    if stale >= patience:
                        break

            tell(phase="evaluating", step=1, total=1)
            new_wer, decode = None, DECODE_OPTIONS[0]
            if best_state:
                _load(layers, best_state)
                new_wer, decode = self._wer(val, DECODE_OPTIONS)
            incumbent = base_wer if prev_wer is None else min(base_wer, prev_wer)
            kept = new_wer is not None and (new_wer < incumbent or (new_wer == incumbent and previous is None))
            report = dict(
                kept=kept, train_clips=len(train), held_out_clips=len(val),
                held_out_words=sum(len(Recognizer.normalize(t).split()) for _, t in val),
                wer_pretrained=base_wer, wer_previous=prev_wer, wer_new=new_wer,
                val_loss_before=base_loss, val_loss_after=best_loss, epochs=len(history),
                parameters=sum(p.numel() for p in params), history=history,
                seconds=round(time.perf_counter() - t0, 1), created=time.time())
            if kept:
                chosen = dict(lora=best_state, decode=list(decode), report=report)
                os.makedirs(os.path.dirname(self.path), exist_ok=True)
                torch.save(chosen, self.path)
            return report
        finally:
            _remove(model, layers)
            for p in model.parameters():
                p.requires_grad_(False)
            model.eval()
            self.activate(chosen)
            if self.rec.device.type == "mps":
                torch.mps.empty_cache()


def _tensor(clip: np.ndarray, augment: bool) -> torch.Tensor:
    t, h, w = clip.shape
    y = x = (h - CROP) // 2
    if augment:
        y, x = random.randint(0, h - CROP), random.randint(0, w - CROP)
        if t >= 16 and random.random() < 0.5:                       # speaking pace
            n = max(12, round(t / random.uniform(0.88, 1.12)))
            clip = clip[np.linspace(0, t - 1, n).round().astype(int)]
            t = n
    v = torch.from_numpy(clip[:, y:y + CROP, x:x + CROP].copy()).float() / 255.0
    v = (v - MEAN) / STD
    if augment:
        if random.random() < 0.5:
            v = v.flip(-1)
        v = v * random.uniform(0.9, 1.1) + random.uniform(-0.1, 0.1)
        if t > 25 and random.random() < 0.5:
            n = random.randint(3, min(6, t // 6))
            s = random.randint(0, t - n)
            v[s:s + n] = 0.0
    return v[None, None]                                            # (1, 1, T, 88, 88)
