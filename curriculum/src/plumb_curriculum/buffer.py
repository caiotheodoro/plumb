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

R54 adds candidate metrics beside that historical definition. The implemented
lattice-aware metric, `numeric_money_guard`, has a precise separation of type
and content evidence: template identity, exception-type key, difficulty,
state, line count, and decoy count never count as duplicate evidence by
themselves. Exact payload identity is a hard duplicate; the committed tolerant
money-multiset matcher is a hard duplicate guard; otherwise similarity is the
maximum Jaccard overlap of numeric-bearing content shingles. Independent
stochastic money/percent content can therefore pass even on the same lattice
cell, while copied money content still fails closed.
"""

from __future__ import annotations

import json
import math
import re
from decimal import Decimal, InvalidOperation
from typing import Any

from plumb_forge.contamination import money_match_kind, signature_of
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


def numeric_shingles(dump: str, k: int = SHINGLE_K) -> set[str]:
    """Shingles that carry at least one numeric value token.

    The lattice-aware content view ignores schema keys and type/template strings
    unless they occur in a window with stochastic numeric content. A same-type
    proposal whose money/percent draws are independent therefore shares little
    or no content evidence, while a copy with one money figure edited still
    shares most numeric-bearing windows.
    """
    toks = _tokenize(dump)
    if not toks:
        return set()
    if len(toks) < k:
        joined = " ".join(toks)
        return {joined} if any(t.startswith("N:") for t in toks) else set()
    return {
        " ".join(toks[i : i + k])
        for i in range(len(toks) - k + 1)
        if any(t.startswith("N:") for t in toks[i : i + k])
    }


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


def finite_payload(value: Any) -> bool:
    """True when every numeric scalar in a mutable payload is finite.

    Schema-valid rows already use finite floats, but pydantic models are
    mutable. Duplicate filters are safety machinery: if post-validation
    mutation introduces NaN or an infinity, comparison evidence is malformed.
    This predicate inspects without normalizing or mutating the object.
    """
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, Decimal):
        return value.is_finite()
    if value is None or isinstance(value, (bool, int, str)):
        return True
    if isinstance(value, BaseModel):
        return all(finite_payload(v) for v in value.__dict__.values())
    if isinstance(value, dict):
        return all(finite_payload(k) and finite_payload(v) for k, v in value.items())
    if isinstance(value, (list, tuple, set, frozenset)):
        return all(finite_payload(v) for v in value)
    return True


def proposal_payload_finite(proposal: Proposal) -> bool:
    return finite_payload(proposal)


def task_payload_finite(task: Task) -> bool:
    return finite_payload(task)


def entry_payload_finite(entry: BufferEntry) -> bool:
    return proposal_payload_finite(entry.proposal) and task_payload_finite(entry.task)


def type_similarity(a: Proposal, b: Proposal) -> float:
    """Blend of the curriculum knobs: injections (0.5), difficulty (0.25),
    state+shape (0.25). 1.0 == the same task type proposed again."""
    if not proposal_payload_finite(a) or not proposal_payload_finite(b):
        return 1.0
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
        self._numeric_shingle_sets: list[set[str]] = []
        for e in entries or []:
            self.add(e)

    def __len__(self) -> int:
        return len(self._entries)

    def add(self, entry: BufferEntry) -> None:
        self._entries.append(entry)
        self._signatures.add(signature_of(entry.task))
        dump = content_dump(entry.task)
        self._shingle_sets.append(shingles(dump))
        self._numeric_shingle_sets.append(numeric_shingles(dump))
        if len(self._entries) > MAX_BUFFER_TASKS:
            self._entries = self._entries[-MAX_BUFFER_TASKS:]
            self._signatures = {signature_of(e.task) for e in self._entries}
            self._shingle_sets = [shingles(content_dump(e.task)) for e in self._entries]
            self._numeric_shingle_sets = [numeric_shingles(content_dump(e.task)) for e in self._entries]

    def contains_exact(self, task: Task) -> bool:
        # Contamination governance recomputes content identity; a stored
        # signature field is evidence about the row, never trusted as identity.
        return signature_of(task) in self._signatures

    def type_similarity_max(self, proposal: Proposal) -> float:
        if not proposal_payload_finite(proposal):
            return 1.0
        if not self._entries:
            return 0.0
        if any(not entry_payload_finite(e) for e in self._entries):
            return 1.0
        return max(type_similarity(proposal, e.proposal) for e in self._entries)

    def content_similarity_max(self, task: Task) -> float:
        if not task_payload_finite(task):
            return 1.0
        if any(not entry_payload_finite(e) for e in self._entries):
            return 1.0
        s = shingles(content_dump(task))
        if not s:
            return 0.0
        return max((jaccard(s, s2) for s2 in self._shingle_sets), default=0.0)

    def numeric_content_similarity_max(self, task: Task) -> float:
        """Maximum Jaccard over numeric-bearing content shingles."""
        if not task_payload_finite(task):
            return 1.0
        if any(not entry_payload_finite(e) for e in self._entries):
            return 1.0
        s = numeric_shingles(content_dump(task))
        if not s:
            # A schema-valid task always has numeric content. Empty numeric
            # evidence is malformed for this metric and must fail closed as a
            # duplicate rather than pass because type similarity is absent.
            return 1.0 if self._entries else 0.0
        return max((jaccard(s, s2) for s2 in self._numeric_shingle_sets), default=0.0)

    def money_content_duplicate(self, task: Task) -> bool:
        """True when the committed tolerant money-multiset control matches.

        Malformed nonfinite payloads are duplicate evidence for this safety
        control. They are never normalized or repaired in place.
        """
        if not task_payload_finite(task):
            return True
        if any(not entry_payload_finite(e) for e in self._entries):
            return True
        try:
            return any(money_match_kind(task, e.task) is not None for e in self._entries)
        except (InvalidOperation, ValueError, TypeError, AttributeError):
            return True

    @staticmethod
    def _finite_unit(value: float) -> bool:
        return math.isfinite(value) and 0.0 <= value <= 1.0

    def novelty_candidate(self, proposal: Proposal, task: Task, candidate: str) -> float:
        """Evaluate one R54 novelty candidate, failing closed on bad evidence.

        `legacy_max_type_content` is the historical metric. `content_all`,
        `type_weighted_content`, `numeric_shingles`, and `numeric_money_guard`
        are the preregistered candidates. A nonfinite or out-of-unit similarity
        is treated as duplicate evidence (novelty 0), as is type confusion in
        the proposal/task objects; a duplicate filter must not fail open.
        """
        try:
            if not isinstance(proposal, Proposal) or not isinstance(task, Task):
                return 0.0
            if not proposal_payload_finite(proposal) or not task_payload_finite(task):
                return 0.0
            if self.contains_exact(task):
                return 0.0
            content_all = self.content_similarity_max(task)
            if candidate == "legacy_max_type_content":
                sim = max(self.type_similarity_max(proposal), content_all)
            elif candidate == "content_all":
                sim = content_all
            elif candidate == "type_weighted_content":
                sim = self.type_similarity_max(proposal) * content_all
            elif candidate == "numeric_shingles":
                sim = self.numeric_content_similarity_max(task)
            elif candidate == "numeric_money_guard":
                if self.money_content_duplicate(task):
                    return 0.0
                sim = self.numeric_content_similarity_max(task)
            else:
                raise ValueError(f"unknown novelty candidate: {candidate}")
            if not self._finite_unit(sim):
                return 0.0
            novelty = 1.0 - sim
            return novelty if self._finite_unit(novelty) else 0.0
        except (AttributeError, TypeError, ValueError, InvalidOperation):
            return 0.0

    def novelty(self, proposal: Proposal, task: Task) -> float:
        """Historical N(q) = 1 - max(type_sim, content_sim); exact is 0."""
        return self.novelty_candidate(proposal, task, "legacy_max_type_content")

    def records(self) -> list[BufferEntry]:
        return list(self._entries)
