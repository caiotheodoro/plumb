"""Task buffer + novelty scoring (exact signature + parameter/type similarity
+ MinHash content near-duplicate).

The blog's novelty term is N(q) = 1 - max sim(q, q_j) over previously proposed
questions q_j. In this closed-world domain the "question" is the Proposal's
parameter vector (injection set, difficulty, shape, state) — that is where
redundancy ("small variations of the same task") shows up first. So novelty is
computed on BOTH:

  type similarity   — Jaccard on the injection set blended with difficulty
                      proximity and state/shape match (the curriculum knobs)
  content similarity — MinHash over normalized shingles of the rendered task
                      (payapp + context) — the ReconForge near-duplicate audit
                      pattern, catching same-shape/different-numbers copies

novelty = 1 - max(type_sim, content_sim); an exact SHA-256 signature hit is 0.
"""

from __future__ import annotations

import json
import re

from plumb_forge.schema import Task
from pydantic import BaseModel

from .schema import Proposal

K_MINHASH = 64
SHINGLE_K = 5
NORM_ROUND = 2
MAX_BUFFER_TASKS = 20_000  # rolling cap; novelty is vs a bounded recent buffer


class BufferEntry(BaseModel):
    proposal: Proposal
    task: Task


def content_dump(task: Task) -> str:
    """Canonical structured dump of task content only (no signature/id/expected)."""
    data = {
        "payapp": task.payapp.model_dump(mode="json"),
        "context": task.context.model_dump(mode="json"),
    }
    return json.dumps(data, sort_keys=True, separators=(",", ":"))


_TOKEN_RE = re.compile(r'"((?:[^"\\]|\\.)*)"|([+-]?\d+(?:\.\d+)?)')


def _tokenize(dump: str) -> list[str]:
    out: list[str] = []
    for m in _TOKEN_RE.finditer(dump):
        key, num = m.group(1), m.group(2)
        if key is not None:
            out.append(f"K:{key}")
        elif num is not None:
            out.append(f"N:{round(float(num), NORM_ROUND):g}")
    return out


def shingles(dump: str, k: int = SHINGLE_K) -> set[str]:
    toks = _tokenize(dump)
    if not toks:
        return set()
    if len(toks) < k:
        return {" ".join(toks)}
    return {" ".join(toks[i : i + k]) for i in range(len(toks) - k + 1)}


def _hash(text: str, seed: int) -> int:
    h = (0x811C9DC5 ^ (seed & 0xFF) * 0x01000193) & 0xFFFFFFFF
    for ch in text:
        h ^= ord(ch)
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def minhash(sset: set[str], k: int = K_MINHASH) -> list[int]:
    if not sset:
        return [0] * k
    return [min(_hash(s, i) for s in sset) for i in range(k)]


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _inj_jaccard(a: Proposal, b: Proposal) -> float:
    sa = {t.value for t in a.injections}
    sb = {t.value for t in b.injections}
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def type_similarity(a: Proposal, b: Proposal) -> float:
    """Blend of the curriculum knobs: injections (0.5), difficulty (0.25),
    state+shape (0.25). 1.0 == the same task type proposed again."""
    inj = _inj_jaccard(a, b)
    diff = 1.0 - abs(a.difficulty - b.difficulty)
    shape = 0.5 * (a.n_lines == b.n_lines) + 0.5 * (a.n_decoy == b.n_decoy)
    state = 1.0 if a.state == b.state else 0.0
    return 0.5 * inj + 0.25 * diff + 0.25 * (0.5 * shape + 0.5 * state)


class TaskBuffer:
    """Rolling buffer of (proposal, task) entries with novelty scoring."""

    def __init__(self, entries: list[BufferEntry] | None = None):
        self._entries: list[BufferEntry] = []
        self._signatures: set[str] = set()
        self._shingle_sets: list[set[str]] = []
        for e in entries or []:
            self.add(e)

    def __len__(self) -> int:
        return len(self._entries)

    def add(self, entry: BufferEntry) -> None:
        self._entries.append(entry)
        self._signatures.add(entry.task.signature)
        self._shingle_sets.append(shingles(content_dump(entry.task)))
        if len(self._entries) > MAX_BUFFER_TASKS:
            self._entries = self._entries[-MAX_BUFFER_TASKS:]
            self._signatures = {e.task.signature for e in self._entries}
            self._shingle_sets = [shingles(content_dump(e.task)) for e in self._entries]

    def contains_exact(self, task: Task) -> bool:
        return task.signature in self._signatures

    def type_similarity_max(self, proposal: Proposal) -> float:
        if not self._entries:
            return 0.0
        return max(type_similarity(proposal, e.proposal) for e in self._entries)

    def content_similarity_max(self, task: Task) -> float:
        s = shingles(content_dump(task))
        if not s:
            return 0.0
        return max((jaccard(s, s2) for s2 in self._shingle_sets), default=0.0)

    def novelty(self, proposal: Proposal, task: Task) -> float:
        """N(q) = 1 - max(type_sim, content_sim); exact duplicate is 0."""
        if self.contains_exact(task):
            return 0.0
        return 1.0 - max(self.type_similarity_max(proposal),
                         self.content_similarity_max(task))

    def records(self) -> list[BufferEntry]:
        return list(self._entries)
