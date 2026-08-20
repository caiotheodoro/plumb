"""Ornith-1.5 proposer clients + strict-JSON parsing.

Backends are pluggable so the spike runs with whatever is available:
  mock   — deterministic uniform sampler (the no-LLM baseline / ablation)
  ollama — local Ollama server (stand-in model today; Ornith GGUF when pulled)
  mlx    — mlx_lm + ornith-ai/Ornith-1.5-9B-MLX from Hugging Face (real proposer)

All backends return a Proposal. Parsing is strict: exactly one JSON object,
with a tolerance for markdown/code-fence wrappers. The Qwen-family chat
template is pinned here (Ornith-1.5 is Qwen-derived; the blog notes vLLM needs
the Qwen template + reasoning_content handling) so every backend feeds the
proposer the same instruction surface.
"""

from __future__ import annotations

import json
import random
import re
import urllib.request
from abc import ABC, abstractmethod

from plumb_forge.schema import ExceptionType

from .schema import Proposal, Scaffold, schema_description

SYSTEM_PROMPT = """You are the task proposer for an AIA G702/G703 pay-application review system.

You propose the NEXT training task for a model that reads a rendered pay
application image and emits PASS or a list of line-level exceptions. Your job
is to grow a curriculum: propose tasks that are VALID, at the model's current
capability FRONTIER (hard but solvable), and NOVEL relative to what is already
solved or proposed.

Output ONLY one JSON object, no prose, no markdown fences. Schema:
{schema}

Rules:
- "injections" lists the exception classes to hide in the pay application
  (0-2 items). PASS tasks use an empty list.
- "difficulty" is 0.0..1.0. Higher difficulty means near-miss off-by-one-cent
  deltas, more decoy SOV lines, and more scan/OCR noise.
- "n_lines" is 4-8 real SOV lines; "n_decoy" is 0-3 extra valid decoy lines.
- "state" selects the retainage/prompt-pay rule registry.
- Prefer tasks AT the frontier: too-easy tasks teach nothing, impossible tasks
  yield no reward. The model currently solves ~{pass_rate:.0%} of easy tasks and
  fails most hard ones.
- Do not repeat injection/difficulty combinations from the recent list.
- "rationale": one sentence explaining why this task is on the frontier.
"""

USER_TEMPLATE = """Recently solved tasks (signature, difficulty, exception types):
{history}

Recently proposed (difficulty, injections):
{recent}

Propose the next task now (JSON only)."""


def extract_json(text: str) -> str | None:
    """Pull the first balanced JSON object out of arbitrary wrapper text."""
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def parse_proposal(text: str) -> Proposal | None:
    """Strictly parse a Proposal from model output; None on any failure."""
    if not text:
        return None
    blob = extract_json(text)
    if blob is None:
        return None
    try:
        data = json.loads(blob)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    try:
        return Proposal.model_validate(data)
    except Exception:
        return None


class Proposer(ABC):
    name = "base"

    @abstractmethod
    def propose(self, history: list[dict], recent: list[dict], seed: int = 0) -> Proposal:
        ...

    def propose_many(self, history: list[dict], recent: list[dict],
                     seeds: list[int]) -> list[Proposal]:
        return [self.propose(history, recent, s) for s in seeds]


def _format_history(history: list[dict], limit: int = 12) -> str:
    if not history:
        return "(none yet — cold start)"
    rows = []
    for h in history[-limit:]:
        rows.append(f"- sig={h.get('signature', '?')[:12]} d={h.get('difficulty'):.2f} "
                    f"types={h.get('types', [])}")
    return "\n".join(rows)


def _format_recent(recent: list[dict], limit: int = 8) -> str:
    if not recent:
        return "(none yet — cold start)"
    rows = []
    for r in recent[-limit:]:
        rows.append(f"- d={r.get('difficulty'):.2f} injections={r.get('injections', [])}")
    return "\n".join(rows)


class MockProposer(Proposer):
    """Deterministic uniform sampler — the no-LLM baseline / ablation.

    Mirrors the seeded generator's own parameter distribution so P0 numbers
    from the mock ARE the random baseline the LLM proposer must beat.
    """

    name = "mock"

    def propose(self, history: list[dict], recent: list[dict], seed: int = 0) -> Proposal:
        rng = random.Random(seed)
        n_exc = rng.choice([0, 1, 1, 2])
        injections = [ExceptionType(rng.choice(list(ExceptionType)))
                      for _ in range(n_exc)]
        return Proposal(
            seed=seed,
            n_lines=rng.randint(4, 8),
            n_decoy=rng.randint(0, round(rng.random() * 3)),
            n_exceptions=n_exc,
            injections=injections,
            difficulty=round(rng.random(), 2),
            state=rng.choice(["DEFAULT", "CA", "TX", "WA"]),
            rationale="(mock proposer — uniform baseline)",
        )


class OllamaProposer(Proposer):
    """Local Ollama backend (http://localhost:11434)."""

    name = "ollama"

    def __init__(self, model: str = "qwen3:8b", url: str = "http://localhost:11434",
                 temperature: float = 0.9):
        self.model = model
        self.url = url.rstrip("/")
        self.temperature = temperature

    def propose(self, history: list[dict], recent: list[dict], seed: int = 0) -> Proposal:
        system = SYSTEM_PROMPT.format(schema=schema_description(), pass_rate=0.5)
        user = USER_TEMPLATE.format(
            history=_format_history(history), recent=_format_recent(recent))
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "think": False,  # disable qwen3-family thinking: faster + clean JSON
            "options": {"temperature": self.temperature, "num_predict": 1024},
            "keep_alive": "30m",
        }
        req = urllib.request.Request(
            f"{self.url}/api/chat",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            body = json.loads(resp.read().decode())
        text = body.get("message", {}).get("content", "")
        proposal = parse_proposal(text)
        if proposal is None:
            raise ValueError(f"Ollama proposer returned unparseable output: {text[:200]!r}")
        if proposal.seed != seed:
            proposal.seed = seed
        return proposal


class MlxProposer(Proposer):
    """mlx_lm backend with ornith-ai/Ornith-1.5-9B-MLX (the real proposer).

    Loads once, lazily. Requires `pip install mlx-lm` and a first run that
    downloads the model from Hugging Face. Uses the model's pinned chat
    template (Qwen-family) for consistent instruction framing.
    """

    name = "mlx"

    def __init__(self, model: str = "ornith-ai/Ornith-1.5-9B-MLX",
                 max_tokens: int = 512, temperature: float = 0.9):
        self.model_id = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._loaded = None

    def _load(self):
        if self._loaded is None:
            import mlx_lm
            model, tokenizer = mlx_lm.load(self.model_id)
            self._loaded = (mlx_lm, model, tokenizer)
        return self._loaded

    def propose(self, history: list[dict], recent: list[dict], seed: int = 0) -> Proposal:
        mlx_lm, model, tokenizer = self._load()
        from mlx_lm.sample_utils import make_sampler
        system = SYSTEM_PROMPT.format(schema=schema_description(), pass_rate=0.5)
        user = USER_TEMPLATE.format(
            history=_format_history(history), recent=_format_recent(recent))
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        try:
            prompt = tokenizer.apply_chat_template(messages, tokenize=False)
        except Exception:
            prompt = f"{system}\n\n{user}"
        sampler = make_sampler(temp=self.temperature)
        text = mlx_lm.generate(
            model, tokenizer, prompt=prompt,
            max_tokens=self.max_tokens, sampler=sampler,
        )
        proposal = parse_proposal(text)
        if proposal is None:
            raise ValueError(f"MLX proposer returned unparseable output: {text[:200]!r}")
        if proposal.seed != seed:
            proposal.seed = seed
        return proposal


class HttpProposer(Proposer):
    """Any OpenAI-compatible /v1/chat/completions endpoint (vLLM, SGLang,
    Ollama's OpenAI shim, etc.) — the EC2 serve path. Qwen-family thinking is
    disabled when the server supports it; the reply is parsed strictly."""

    name = "http"

    def __init__(self, base_url: str = "http://localhost:8000/v1",
                 model: str = "ornith-9b", api_key: str = "EMPTY",
                 temperature: float = 0.9, max_tokens: int = 1024):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens

    def propose(self, history: list[dict], recent: list[dict], seed: int = 0) -> Proposal:
        system = SYSTEM_PROMPT.format(schema=schema_description(), pass_rate=0.5)
        user = USER_TEMPLATE.format(
            history=_format_history(history), recent=_format_recent(recent))
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key and self.api_key != "EMPTY":
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode(), headers=headers)
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = json.loads(resp.read().decode())
        text = (data.get("choices") or [{}])[0].get("message", {}).get("content", "")
        proposal = parse_proposal(text)
        if proposal is None:
            raise ValueError(f"HTTP proposer returned unparseable output: {text[:200]!r}")
        if proposal.seed != seed:
            proposal.seed = seed
        return proposal


BACKENDS = {"mock": MockProposer, "ollama": OllamaProposer, "mlx": MlxProposer, "http": HttpProposer}


def make_proposer(backend: str, **kwargs) -> Proposer:
    cls = BACKENDS.get(backend)
    if cls is None:
        raise ValueError(f"unknown backend {backend!r}; choose from {sorted(BACKENDS)}")
    return cls(**kwargs)