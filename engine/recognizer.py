"""Visual speech recognition with the pretrained Auto-AVSR video-only model.

3D-conv + ResNet-18 frontend -> 12-block Conformer -> joint CTC / attention beam
search with a transformer language model. Input is 96x96 grayscale mouth patches at
25 fps. No audio path exists anywhere in this file or in the model.

Model wrapper adapted from SilentFlow (MIT, (c) 2026 Ali Hosseini); the network code
in espnet/ is Apache-2.0 (ESPnet, Auto-AVSR).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from espnet.asr.asr_utils import get_model_conf, torch_load
from espnet.nets.lm_interface import dynamic_import_lm
from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
from fast_beam import beam_search

HERE = os.path.dirname(os.path.abspath(__file__))
MEAN, STD, CROP = 0.421, 0.165, 88
SPACE = "\u2581"
TEMPERATURE = 2.0       # softens beam scores before they become word confidences


@dataclass
class DecodeConfig:
    beam: int = 10
    nbest: int = 8
    ctc_weight: float = 0.1
    lm_weight: float = 0.3


@dataclass
class Word:
    text: str
    conf: float
    alts: list[tuple[str, float]] = field(default_factory=list)


@dataclass
class Result:
    words: list[Word]
    nbest: list[tuple[str, float]]
    encode_ms: float
    search_ms: float

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)

    @property
    def confidence(self) -> float:
        return float(np.mean([w.conf for w in self.words])) if self.words else 0.0


def pick_device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class Recognizer:
    def __init__(self, models_dir: str, device: str | None = None, random_weights: bool = False):
        """random_weights builds the full-size network without downloaded weights. It exists
        for tests and speed checks only; its text output is meaningless."""
        self.device = pick_device(device)
        self.random_weights = random_weights
        with open(os.path.join(HERE, "unigram5000_units.txt"), encoding="utf-8") as f:
            self.tokens = ["<blank>"] + [l.split()[0] for l in f.read().splitlines()] + ["<eos>"]
        self.index = {t: i for i, t in enumerate(self.tokens)}
        odim = len(self.tokens)

        vsr, lm = os.path.join(models_dir, "vsr"), os.path.join(models_dir, "lm")
        with open(os.path.join(vsr, "model.json"), "rb") as f:
            conf = json.load(f)
        args = argparse.Namespace(**(conf if isinstance(conf, dict) else conf[2]))
        self.model = E2E(odim, args)
        if not random_weights:
            state = torch.load(os.path.join(vsr, "model.pth"), map_location="cpu", weights_only=True)
            self.model.load_state_dict(state)
        self.model.to(self.device).eval()

        lm_path = os.path.join(lm, "model.pth")
        lm_args = get_model_conf(lm_path, os.path.join(lm, "model.json"))
        lm_class = dynamic_import_lm(getattr(lm_args, "model_module", "default"), lm_args.backend)
        self.lm = lm_class(odim, lm_args)
        if not random_weights:
            torch_load(lm_path, self.lm)
        self.lm.to(self.device).eval()

        import sentencepiece as spm
        self.sp = spm.SentencePieceProcessor(model_file=os.path.join(HERE, "unigram5000.model"))
        self.cfg = DecodeConfig()
        self.hotwords: list[list[int]] = []
        self.parameters = sum(p.numel() for p in self.model.parameters())

    # -- text <-> tokens ---------------------------------------------------------------
    @staticmethod
    def normalize(text: str) -> str:
        text = text.upper().replace("\u2019", "'")
        return " ".join(re.sub(r"[^A-Z0-9' ]+", " ", text).split())

    def encode_text(self, text: str) -> list[int]:
        pieces = self.sp.encode(self.normalize(text), out_type=str)
        return [self.index[p] for p in pieces if p in self.index]

    def to_text(self, ids: list[int]) -> str:
        s = "".join(self.tokens[i] for i in ids if 0 < i < len(self.tokens) - 1)
        return " ".join(s.replace(SPACE, " ").split())

    def set_vocabulary(self, phrases: list[str]) -> None:
        """Names and terms to favour, e.g. "Aryan", "Bharathidasan"."""
        self.hotwords = [ids for p in phrases if (ids := self.encode_text(p))]

    # -- inference ---------------------------------------------------------------------
    @staticmethod
    def prepare(clip: np.ndarray) -> torch.Tensor:
        """uint8 (T, 96, 96) -> normalised (1, T, 88, 88)."""
        o = (clip.shape[1] - CROP) // 2
        x = torch.from_numpy(clip[:, o:o + CROP, o:o + CROP].copy()).float().div_(255.0)
        return ((x - MEAN) / STD).unsqueeze(0)

    def _sync(self):
        if self.device.type == "mps":
            torch.mps.synchronize()

    @torch.no_grad()
    def encode(self, clip: np.ndarray) -> torch.Tensor:
        return self.model.encode(self.prepare(clip).to(self.device))

    @torch.no_grad()
    def partial(self, clip: np.ndarray) -> tuple[list[Word], float]:
        """Fast live guess: encoder plus greedy CTC, no beam search or language model."""
        t0 = time.perf_counter()
        logp = self.model.ctc.log_softmax(self.encode(clip).unsqueeze(0))[0].float().cpu().numpy()
        best, prob = logp.argmax(-1), np.exp(logp.max(-1))
        ids, ps, prev = [], [], 0
        for i, p in zip(best.tolist(), prob.tolist()):
            if i != prev and i != 0 and i != len(self.tokens) - 1:
                ids.append(i)
                ps.append(p)
            elif i == prev and i != 0 and ps:
                ps[-1] = max(ps[-1], p)
            prev = i
        words = [Word(w, c) for w, c in self._group(ids, ps)]
        return words, (time.perf_counter() - t0) * 1e3

    @torch.no_grad()
    def recognize(self, clip: np.ndarray) -> Result:
        t0 = time.perf_counter()
        enc = self.encode(clip)
        self._sync()
        t1 = time.perf_counter()
        c = self.cfg
        hyps = beam_search(self.model, self.lm, enc, beam=max(c.beam, c.nbest), ctc_weight=c.ctc_weight,
                           lm_weight=c.lm_weight, nbest=c.nbest, hotwords=self.hotwords)
        words = self._words(enc, hyps)
        t2 = time.perf_counter()
        return Result(words, [(self.to_text(ids), s) for s, ids in hyps], (t1 - t0) * 1e3, (t2 - t1) * 1e3)

    def _group(self, ids: list[int], probs: list[float]) -> list[tuple[str, float]]:
        out: list[tuple[str, list[float]]] = []
        for i, p in zip(ids, probs):
            piece = self.tokens[i]
            if piece.startswith(SPACE) or not out:
                out.append((piece.replace(SPACE, ""), [p]))
            else:
                out[-1] = (out[-1][0] + piece, out[-1][1] + [p])
        return [(w, float(np.exp(np.mean(np.log(np.maximum(ps, 1e-6)))))) for w, ps in out if w]

    def _token_probs(self, enc: torch.Tensor, ids: list[int]) -> list[float]:
        """Decoder probability of each chosen token, in one teacher-forced pass."""
        eos = self.model.odim - 1
        ys = torch.tensor([[eos] + ids], device=enc.device)
        n = ys.size(1)
        mask = torch.tril(torch.ones(n, n, dtype=torch.bool, device=enc.device)).unsqueeze(0)
        logits, _ = self.model.decoder(ys, mask, enc.unsqueeze(0), None)
        p = logits[0, :-1].softmax(-1)
        return p[torch.arange(len(ids), device=enc.device), torch.tensor(ids, device=enc.device)].float().cpu().tolist()

    def _words(self, enc: torch.Tensor, hyps: list[tuple[float, list[int]]]) -> list[Word]:
        hyps = [(s, ids) for s, ids in hyps if ids]
        if not hyps:
            return []
        grouped = self._group(hyps[0][1], self._token_probs(enc, hyps[0][1]))
        posts = agreement([(s, self.to_text(ids).split()) for s, ids in hyps])
        if len(posts) != len(grouped):
            return [Word(w, p) for w, p in grouped]
        return [Word(w, math.sqrt(p * post), alts)
                for (w, p), (post, alts) in zip(grouped, posts)]


def align_words(ref: list[str], hyp: list[str]) -> tuple[int, list[str | None]]:
    """Levenshtein alignment. Returns distance and, per ref word, the hyp word opposite it."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=int)
    d[:, 0], d[0, :] = np.arange(n + 1), np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    out: list[str | None] = [None] * n
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            i, j = i - 1, j - 1
            out[i] = hyp[j]
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return int(d[n, m]), out


def agreement(hyps: list[tuple[float, list[str]]]) -> list[tuple[float, list[tuple[str, float]]]]:
    """How much of the beam's probability mass agrees with each word of the best
    hypothesis, and which words the rest of the beam proposed instead."""
    s = np.array([h[0] for h in hyps], dtype=np.float64) / TEMPERATURE
    p = np.exp(s - s.max())
    p /= p.sum()
    best = hyps[0][1]
    mass = [0.0] * len(best)
    alts: list[dict[str, float]] = [{} for _ in best]
    for weight, (_, words) in zip(p, hyps):
        for k, w in enumerate(align_words(best, words)[1]):
            if w == best[k]:
                mass[k] += weight
            elif w is not None:
                alts[k][w] = alts[k].get(w, 0.0) + weight
    return [(min(1.0, m), sorted(((w, float(v)) for w, v in a.items()), key=lambda x: -x[1])[:3])
            for m, a in zip(mass, alts)]


def wer(ref: str, hyp: str) -> tuple[int, int]:
    """(word errors, reference words)."""
    r, h = Recognizer.normalize(ref).split(), Recognizer.normalize(hyp).split()
    return align_words(r, h)[0], len(r)
