"""Framing between the Mac app and this engine, over the process's own stdin/stdout.

Each message is: uint32 header length, uint32 payload length (little endian), a JSON
header, then raw bytes. Private to the two processes: no network port is opened.
"""

from __future__ import annotations

import json
import os
import struct
import threading

HEAD = struct.Struct("<II")
LIMIT = 64 * 1024 * 1024


class Channel:
    def __init__(self, reader, writer):
        self.r, self.w = reader, writer
        self.lock = threading.Lock()

    @classmethod
    def stdio(cls) -> "Channel":
        """Claim stdin/stdout, then point stdout at stderr so that library chatter
        can never corrupt the message stream."""
        r = os.fdopen(os.dup(0), "rb", buffering=1 << 20)
        w = os.fdopen(os.dup(1), "wb", buffering=0)
        os.dup2(2, 1)
        return cls(r, w)

    def _exact(self, n: int) -> bytes | None:
        data = self.r.read(n)
        return data if data is not None and len(data) == n else None

    def receive(self) -> tuple[dict, bytes] | None:
        head = self._exact(HEAD.size)
        if head is None:
            return None
        n, m = HEAD.unpack(head)
        if n > LIMIT or m > LIMIT:
            raise ValueError("message too large")
        body = self._exact(n)
        payload = self._exact(m) if m else b""
        if body is None or payload is None:
            return None
        return json.loads(body), payload

    def send(self, header: dict, payload: bytes = b"") -> None:
        body = json.dumps(header, separators=(",", ":"), allow_nan=False).encode()
        data = memoryview(HEAD.pack(len(body), len(payload)) + body + payload)
        with self.lock:
            while data:
                data = data[self.w.write(data):]
