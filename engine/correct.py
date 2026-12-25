"""Readable text, plus an optional local language model for look-alike words.

The recogniser's own transformer language model already uses sentence context while
decoding. This optional second pass asks a model served by Ollama on this Mac to choose
between look-alike words. Nothing leaves the computer, and an edit is thrown away unless
it stays close to what the lips showed.
"""

from __future__ import annotations

import json
import re
import urllib.request

from recognizer import Recognizer, align_words

OLLAMA = "http://127.0.0.1:11434"
QUESTION = re.compile(
    r"^(what|when|where|who|whom|whose|which|why|how|is|are|am|was|were|do|does|did|can|could|will|would|"
    r"should|shall|may|might|have|has|had|isn't|aren't|don't|doesn't|didn't|can't|couldn't|won't|wouldn't)\b", re.I)

# Sounds that look the same on the lips fall in the same class.
VISEMES = [("PH", "F"), ("SH", "J"), ("CH", "J"), ("TH", "Q")]
CLASSES = {**dict.fromkeys("PBM", "p"), **dict.fromkeys("FV", "f"), **dict.fromkeys("TDNSZLCKGXHQY", "t"),
           **dict.fromkeys("JR", "j"), **dict.fromkeys("WOU", "o"), **dict.fromkeys("AEI", "a")}


def pretty(text: str, vocabulary: list[str] = ()) -> str:
    """The model emits capitals without punctuation; make that readable."""
    if not text:
        return ""
    s = text.lower()
    s = re.sub(r"\bi(?=\b|')", "I", s)
    for v in vocabulary:
        if v.strip():
            s = re.sub(rf"\b{re.escape(v.strip())}\b", lambda _: v.strip(), s, flags=re.I)
    return s[0].upper() + s[1:]


def punctuate(sentence: str) -> str:
    if not sentence or sentence[-1] in ".?!":
        return sentence
    return sentence + ("?" if QUESTION.match(sentence) and len(sentence.split()) > 2 else ".")


def lip_shape(word: str) -> str:
    w = Recognizer.normalize(word).replace("'", "")
    for a, b in VISEMES:
        w = w.replace(a, b)
    out = ""
    for ch in w:
        c = CLASSES.get(ch, ch)
        if not out or out[-1] != c:
            out += c
    return out


def looks_alike(a: str, b: str) -> bool:
    x, y = lip_shape(a), lip_shape(b)
    d, _ = align_words(list(x), list(y))
    return x[:1] == y[:1] and d <= max(1, len(x) // 3)


def models() -> list[str]:
    try:
        with urllib.request.urlopen(OLLAMA + "/api/tags", timeout=1.0) as r:
            return [m["name"] for m in json.load(r).get("models", [])]
    except Exception:
        return []


def correct(best: str, nbest: list[str], context: list[str], model: str, timeout: float = 6.0) -> str | None:
    """Returns replacement text, or None to keep the recogniser's reading."""
    prompt = (
        "A lip-reading system produced these guesses for one spoken English sentence, best first. "
        "Some words may be wrong because different words look the same on the lips.\n"
        + "".join(f"- {n}\n" for n in nbest[:5])
        + ("Earlier sentences: " + " | ".join(context[-3:]) + "\n" if context else "")
        + "Write the single most likely sentence. Change only words that make no sense, keep the same number of "
          "words, and never answer or add to it. Reply with the sentence alone.")
    body = json.dumps(dict(model=model, prompt=prompt, stream=False, think=False,
                           options=dict(temperature=0, num_predict=60))).encode()
    try:
        req = urllib.request.Request(OLLAMA + "/api/generate", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            reply = json.load(r).get("response", "")
    except Exception:
        return None
    lines = [l for l in reply.strip().splitlines() if l.strip()]
    return accept(best, Recognizer.normalize(lines[-1]) if lines else "", nbest)


def accept(best: str, proposal: str, nbest: list[str]) -> str | None:
    """Reject a rewrite that is more than swapped look-alike words."""
    a, b = best.split(), proposal.split()
    if not b or a == b or len(a) != len(b):
        return None
    seen = {w for n in nbest for w in n.split()}
    changed = [(x, y) for x, y in zip(a, b) if x != y]
    if len(changed) > max(1, len(a) // 3):
        return None
    return proposal if all(y in seen or looks_alike(x, y) for x, y in changed) else None
