"""Decides, from lip movement alone, when silent speech starts and stops."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from vision import FPS, Stored, Track, extract


@dataclass
class Request:
    seg: int
    final: bool
    clip: np.ndarray
    start: float
    end: float


@dataclass
class Event:
    kind: str              # "start" | "drop" | "request"
    seg: int
    request: Request | None = None
    reason: str = ""


class Segmenter:
    WINDOW = 0.40          # seconds over which lip motion is measured
    PRE_ROLL = 0.40        # kept before the first movement
    MIN_ACTIVE = 0.30      # shorter bursts are twitches, not speech
    MAX_LEN = 12.0
    KEEP = 16.0

    def __init__(self, threshold: float = 0.009, hangover: float = 0.8):
        self.threshold = threshold
        self.hangover = hangover
        self.partial_every = 0.6
        self.items: deque[Stored] = deque()
        self.shapes: deque[tuple[float, np.ndarray]] = deque()
        self.motion = 0.0
        self.seg: dict | None = None
        self.manual = False
        self.next_id = 1
        self.last_face = float("-inf")

    @property
    def speaking(self) -> bool:
        return self.seg is not None

    def reset(self) -> list[Event]:
        ev = [Event("drop", self.seg["id"], reason="stopped")] if self.seg else []
        self.items.clear()
        self.shapes.clear()
        self.seg, self.manual, self.motion = None, False, 0.0
        return ev

    def _open(self, start: float, t: float) -> Event:
        self.seg = dict(id=self.next_id, start=start, first=t, last=t, partial=t)
        self.next_id += 1
        return Event("start", self.seg["id"])

    def push(self, tr: Track, item: Stored) -> list[Event]:
        t = tr.t
        self.last_face = t
        self.items.append(item)
        oldest = min(t - 2.0, (self.seg["start"] if self.seg else t) - 0.2)
        oldest = max(oldest, t - self.KEEP)
        while self.items and self.items[0].t < oldest:
            self.items.popleft()

        # RMS deviation of the 40 lip points from their mean over the window,
        # in units of the distance between the eyes.
        self.shapes.append((t, tr.shape))
        while self.shapes and self.shapes[0][0] < t - self.WINDOW:
            self.shapes.popleft()
        if len(self.shapes) >= 3:
            s = np.stack([x[1] for x in self.shapes])
            self.motion = float(np.sqrt(((s - s.mean(0)) ** 2).sum(-1).mean()))
        else:
            self.motion = 0.0

        ev: list[Event] = []
        if self.manual or self.motion > self.threshold:
            if self.seg is None:
                ev.append(self._open(t - self.PRE_ROLL, t))
            else:
                self.seg["last"] = t
        s = self.seg
        if s is None:
            return ev
        if not self.manual and t - s["last"] > self.hangover:
            ev += self._finish(min(t, s["last"] + 0.12))
        elif not self.manual and t - s["start"] > self.MAX_LEN:
            cut = self._quietest(t - 2.5, t - 0.2) or t
            ev += self._finish(cut)
            ev.append(self._open(cut, t))
        elif t - s["partial"] >= self.partial_every and t - s["start"] > 0.9:
            s["partial"] = t
            clip = extract(list(self.items), s["start"], t)
            if clip is not None:
                ev.append(Event("request", s["id"], Request(s["id"], False, clip, s["start"], t)))
        return ev

    def no_face(self, t: float) -> list[Event]:
        self.shapes.clear()
        self.motion = 0.0
        if self.seg and not self.manual and t - self.last_face > 0.8:
            return self._finish(self.last_face)
        return []

    def begin_manual(self, t: float) -> list[Event]:
        """Calibration takes: everything until end_manual is one utterance."""
        ev = [Event("drop", self.seg["id"], reason="replaced")] if self.seg else []
        self.manual = True
        ev.append(self._open(t - 0.2, t))
        return ev

    def end_manual(self, t: float) -> np.ndarray | None:
        self.manual = False
        s, self.seg = self.seg, None
        if s is None:
            return None
        return extract(list(self.items), s["start"], min(t, self.last_face))

    def _quietest(self, a: float, b: float) -> float | None:
        near = [i for i in self.items if a <= i.t <= b]
        return min(near, key=lambda i: i.openness).t if near else None

    def _finish(self, end: float) -> list[Event]:
        s, self.seg = self.seg, None
        # The motion window lags, so a single twitch still reads as ~WINDOW of activity.
        if s["last"] - s["first"] < self.MIN_ACTIVE:
            return [Event("drop", s["id"], reason="too short")]
        clip = extract(list(self.items), s["start"], end)
        if clip is None or len(clip) < FPS * 0.5:
            return [Event("drop", s["id"], reason="too short")]
        return [Event("request", s["id"], Request(s["id"], True, clip, s["start"], end))]
