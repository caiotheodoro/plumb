"""Benchmark eval: score a model provider against the golden task set.

Usage:
  python -m plumb_model.benchmark_eval --tasks-file ../forge/data/benchmark.jsonl \
      [--model mock|deepseek-v4-flash|Qwen/Qwen3.8-2.4T-A95B] [--concurrency 8]

JSONL checkpointing (CONTRACTS.md §6): rows are keyed by task_id; on resume
only tasks not already scored are run and new rows are appended. Scoring uses
plumb_forge.score with a normalization bridge so free-string model output maps
to forge enum values (unknown -> dropped, never silent corruption).

plumb_forge must be importable (pytest sets ../forge/src via pyproject;
otherwise PYTHONPATH=src:../forge/src).
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import hashlib
import json
import logging
import os
import threading
import urllib.request
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .config import get_config
from .dataset_builder import USER_PROMPT
from .extract import (
    EXTRACT_PROMPT,
    IMAGE_MAX_SIDE,
    field_accuracy,
    field_prf,
    oracle_from_extraction,
    parse_extraction,
    resize_image,
    summarize_extract,
)
from .schema import SYSTEM_PROMPT, VerdictOut, parse

_log = logging.getLogger(__name__)


@contextlib.contextmanager
def _no_grad():
    try:
        import torch
    except ImportError:
        yield
        return
    with torch.no_grad():
        yield

# --- normalization bridge: free-string model output -> forge enum values -----

_TYPE_ALIASES: dict[str, set[str]] = {
    "MATH_ERROR": {"MATH ERROR", "MATH", "ARITHMETIC", "ARITHMETIC ERROR",
                   "MATHEMATICAL ERROR", "LINE ARITHMETIC", "MATH ERR",
                   "LINE ITEM ARITHMETIC", "LINE ITEM ARITHMETIC ERROR"},
    "OVERPAYMENT": {"OVER PAYMENT", "OVERPAID", "OVER-CERTIFIED",
                    "OVERCERTIFIED", "OVER CERTIFIED", "OVER-PAYMENT"},
    "CO_EXCEEDED": {"CHANGE ORDER EXCEEDED", "CO EXCEEDED",
                    "CHANGE ORDER EXCEED", "CO EXCEED", "CHANGE ORDER",
                    "CHANGE_ORDER", "CO", "CHANGE ORDER AMOUNT"},
    "TOTAL_MISMATCH": {"TOTAL MISMATCH", "SUMMARY MISMATCH", "G702 MISMATCH",
                       "TOTALS MISMATCH", "TOTAL DOES NOT TIE", "TOTAL",
                       "TIE OUT", "TIEOUT", "DOES NOT TIE"},
    "RETAINAGE_ERROR": {"RETAINAGE ERROR", "RETENTION ERROR", "RETAINAGE",
                        "RETENTION", "RETAINAGE IS INCORRECT"},
    "PRIOR_PAYMENT_ERROR": {"PRIOR PAYMENT ERROR", "PRIOR PAYMENTS ERROR",
                            "CURRENT DUE ERROR", "PAYMENT DUE ERROR",
                            "PRIOR PAYMENT", "CURRENT DUE"},
    "WAIVER_MISSING": {"WAIVER MISSING", "MISSING WAIVER",
                       "LIEN WAIVER MISSING", "WAIVER", "WAIVER NOT PROVIDED",
                       "WAIVERS", "LIEN WAIVERS", "MISSING LIEN WAIVER"},
    "DOUBLE_COUNT": {"DOUBLE COUNT", "DOUBLE-COUNTED", "DOUBLE COUNTED",
                     "DUPLICATE LINE", "DUPLICATED LINE", "DUPLICATE",
                     "DOUBLE COUNTED LINE", "DUPLICATE LINE ITEM",
                     "DUPLICATE LINE ITEMS"},
    "PERCENT_OVERSTATED": {"PERCENT OVERSTATED", "% COMPLETE OVERSTATED",
                           "PERCENT COMPLETE OVERSTATED", "PCT OVERSTATED"},
}

_SEVERITY_ALIASES: dict[str, set[str]] = {
    "HIGH": {"HIGH", "CRITICAL", "MAJOR", "SEVERE"},
    "MEDIUM": {"MEDIUM", "MED", "MODERATE"},
    "LOW": {"LOW", "MINOR", "TRIVIAL"},
}


def _norm(s: str) -> str:
    """Uppercase, fold `_`/`-` to spaces, collapse whitespace.

    Without the separator fold, `duplicate_line_item` and `line-item
    arithmetic` miss aliases that differ only in punctuation, and the
    exception is silently dropped before scoring -- which measures the
    bridge, not the model.
    """
    return " ".join(s.upper().replace("_", " ").replace("-", " ").split())


def normalize_type(raw: str) -> str | None:
    key = _norm(raw)
    for enum, aliases in _TYPE_ALIASES.items():
        if key == enum or key in aliases:
            return enum
    return None


def normalize_severity(raw: str) -> str | None:
    key = _norm(raw)
    for enum, aliases in _SEVERITY_ALIASES.items():
        if key == enum or key in aliases:
            return enum
    return None


def to_forge_verdict(out: VerdictOut | None):
    """Model VerdictOut -> forge Verdict via the normalization bridge.

    Exceptions whose type/severity don't normalize are dropped (logged), so a
    free-string drift can never silently corrupt a score. None -> None (miss).
    """
    if out is None:
        return None
    from plumb_forge.schema import Exception_, Verdict

    exceptions = []
    for e in out.exceptions:
        t = normalize_type(e.type)
        s = normalize_severity(e.severity)
        if t is None or s is None:
            _log.warning("dropping un-normalizable exception type=%r severity=%r",
                         e.type, e.severity)
            continue
        exceptions.append(Exception_(
            type=t, severity=s, line=e.line, observed=e.observed,
            corrected=e.corrected, citation=e.citation, correction=e.correction))
    return Verdict(verdict=out.verdict, exceptions=exceptions)


# --- provider adapters -------------------------------------------------------

_USER_AGENT = "plumb-benchmark-eval/1.0"
# Reasoning-heavy frontier models on a full G702/G703 image can exceed the
# 120s default. Override with PLUMB_HTTP_TIMEOUT (seconds).
_HTTP_TIMEOUT = int(os.environ.get("PLUMB_HTTP_TIMEOUT", "120"))


def _default_post(url: str, headers: dict, body: dict, timeout: int = 0,
                  max_retries: int = 5) -> dict:
    timeout = timeout or _HTTP_TIMEOUT
    import time
    last = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode(),
            # A User-Agent is required: Cloudflare-fronted gateways (e.g.
            # opencode.ai/zen) reject urllib's default UA with 403 "error
            # code: 1010" before the request ever reaches the provider,
            # which reads as an auth failure but is not one.
            headers={"Content-Type": "application/json",
                     "User-Agent": _USER_AGENT, **headers},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            last = e
            if e.code == 429:  # rate-limited: back off and retry
                wait = 2 ** attempt + 0.5
                time.sleep(wait)
                continue
            if e.code >= 500:
                time.sleep(2 ** attempt)
                continue
            raise
    assert last is not None
    raise last


class Provider(ABC):
    name: str = ""

    @abstractmethod
    def predict(self, task, img_bytes: bytes) -> str:
        """Return the raw model answer text (or raise)."""


class MockProvider(Provider):
    name = "mock"

    def predict(self, task, img_bytes: bytes) -> str:
        return task.expected.model_dump_json()


class APIProvider(Provider):
    """OpenAI-compatible /v1/chat/completions client.

    `base_url` defaults to the generic LLM_BASE_URL; per-model env keys
    (QWEN_BASE_URL / DEEPSEEK_BASE_URL) override. The API key is read from the
    per-model env key (QWEN_API_KEY / DEEPSEEK_API_KEY), then the generic
    LLM_API_KEY. `post` is injectable for tests.
    """

    base_url_env: str = ""
    api_key_env: str = ""
    text_mode: bool = False  # True = serialize pay-app as text (text-only APIs)
    extra: dict = {}          # extra top-level request fields (e.g. thinking)
    _post = staticmethod(_default_post)

    def _base_url(self) -> str:
        cfg = get_config()
        if self.base_url_env:
            env_url = os.environ.get(self.base_url_env)
            if env_url:
                return env_url
            cfg_url = getattr(cfg, self.base_url_env.lower(), "")
            if cfg_url:
                return cfg_url
        return (cfg.qwen_base_url or cfg.deepseek_base_url or cfg.llm_base_url
                or os.environ.get("LLM_BASE_URL", ""))

    def _api_key(self) -> str:
        if self.api_key_env and os.environ.get(self.api_key_env):
            return os.environ[self.api_key_env]
        cfg = get_config()
        return (getattr(cfg, self.api_key_env.lower(), "") if self.api_key_env else "")\
            or os.environ.get("LLM_API_KEY", "") or cfg.llm_api_key

    def _payload(self, img_bytes: bytes) -> dict:
        image_b64 = base64.b64encode(img_bytes).decode()
        return {
            "model": self.name,
            "temperature": 0,
            "max_tokens": 16000,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
                    {"type": "text", "text": USER_PROMPT},
                ]},
            ],
        }

    def _payload_text(self, task) -> dict:
        lines = []
        p, c = task.payapp, task.context
        def money(v):
            return f"{v:.2f}"  # full currency precision, no %g truncation
        lines.append("G702 APPLICATION AND CERTIFICATION FOR PAYMENT")
        lines.append(f"1. Original contract sum: {money(c.contract_sum)}")
        lines.append(f"2. Total completed + stored: {money(p.completed_stored)}")
        lines.append(f"4. Less retainage: {money(p.less_retainage)}")
        lines.append(f"6. Less prior payments: {money(p.prior_payments)}")
        lines.append(f"8. Current payment due: {money(p.current_due)}")
        lines.append(f"State: {c.state}  retainage %: {c.retainage_pct:.4f}  "
                     f"waiver coverage: {money(c.waiver_amount)}")
        lines.append("")
        lines.append("G703 SCHEDULE OF VALUES")
        for i, line in enumerate(p.lines):
            prior = c.prior_cumulative.get(line.description, 0.0)
            lines.append(
                f"{i+1}. {line.description}: contract={money(line.contract_amount)} "
                f"%complete={line.percent_complete:.4f} this-period={money(line.this_period)} "
                f"cumulative={money(line.cumulative)} balance={money(line.balance)} "
                f"prior-cumulative={money(prior)}")
        lines.append("")
        for co in c.change_orders:
            lines.append(f"Change order {co.number}: approved={money(co.approved_amount)} "
                         f"applied={money(co.applied_amount)}")
        text = "\n".join(lines)
        return {
            "model": self.name,
            "temperature": 0,
            "max_tokens": 16000,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": text + "\n\nEmit only the verdict JSON."},
            ],
        }

    def predict(self, task, img_bytes: bytes) -> str:
        base = self._base_url().rstrip("/")
        if not base:
            raise NotImplementedError(
                f"{self.name}: no endpoint configured; set LLM_BASE_URL "
                f"(or {self.base_url_env or 'QWEN_BASE_URL'})")
        headers = {"Authorization": f"Bearer {self._api_key()}"} if self._api_key() else {}
        body = self._payload_text(task) if self.text_mode else self._payload(img_bytes)
        body = {**body, **self.extra}
        data = self._post(f"{base}/chat/completions", headers, body)
        return data["choices"][0]["message"]["content"]


class QwenFrontier(APIProvider):
    name = "Qwen/Qwen3.8-2.4T-A95B"
    base_url_env = "QWEN_BASE_URL"
    api_key_env = "QWEN_API_KEY"


class DeepSeekFlash(APIProvider):
    name = "deepseek-v4-flash"
    base_url_env = "DEEPSEEK_BASE_URL"
    api_key_env = "DEEPSEEK_API_KEY"
    text_mode = True  # DeepSeek API is text-only
    extra = {"thinking": {"type": "disabled"}}  # force non-thinking verdict output


class OpenAIVision(APIProvider):
    """OpenAI vision reference model (the OpenAI key serves OpenAI models,
    not Qwen/Qwen3.8-2.4T-A95B — that name only exists on a Qwen endpoint)."""
    name = os.environ.get("OPENAI_MODEL", "gpt-4o")
    base_url_env = "QWEN_BASE_URL"
    api_key_env = "QWEN_API_KEY"


class ModelIDProvider(APIProvider):
    """OpenAI-compatible provider keyed to an explicit model id.

    Used for router endpoints (e.g. Bluesminds) that serve many model
    families through one key. Set MODEL_BASE_URL / MODEL_API_KEY and pass
    the model id via --model-name.
    """
    base_url_env = "MODEL_BASE_URL"
    api_key_env = "MODEL_API_KEY"

    def __init__(self, name: str = ""):
        self.name = name


class LocalHFProvider(Provider):
    """transformers/peft VLM: zero-shot base or a trained LoRA adapter.

    Lazy imports so tests never need torch. GPU-serialized (no threads).
    """

    name = "local"

    def __init__(self, model_name: str | None = None, adapter_path: str | None = None,
                 mode: str = "extract"):
        self.model_name = model_name
        self.adapter_path = adapter_path
        self.mode = mode
        self._pipe: tuple[Any, Any] | None = None

    def predict(self, task, img_bytes: bytes) -> str:
        if self._pipe is None:
            self._pipe = self._load()
        model, processor = self._pipe
        from plumb_forge.schema import Task
        if not isinstance(task, Task):
            Task.model_validate(task)
        img = resize_image(self._to_pil(img_bytes), IMAGE_MAX_SIDE)
        # Same IMAGE_MAX_SIDE as train (Round 0: train/eval pixel mismatch
        # collapsed parse rate to ~0). Qwen2.5-VL: image + extract prompt.
        prompt = EXTRACT_PROMPT if self.mode == "extract" else (
            SYSTEM_PROMPT + "\n\n" + USER_PROMPT)
        messages = [
            {"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ]},
        ]
        tmpl_kwargs = {"tokenize": False, "add_generation_prompt": True}
        try:
            text = processor.apply_chat_template(
                messages, enable_thinking=False, **tmpl_kwargs)
        except TypeError:
            text = processor.apply_chat_template(messages, **tmpl_kwargs)
        inputs = processor(text=[text], images=[img],
                           return_tensors="pt", padding=True)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with _no_grad():
            outputs = model.generate(**inputs, max_new_tokens=1024,
                                     do_sample=False)
        return processor.decode(outputs[0][inputs["input_ids"].shape[1]:],
                                skip_special_tokens=True)

    @staticmethod
    def _to_pil(img_bytes: bytes):
        from io import BytesIO

        from PIL import Image
        return Image.open(BytesIO(img_bytes)).convert("RGB")

    def _load(self):
        try:
            from peft import PeftModel
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as e:
            raise NotImplementedError(
                "LocalHFProvider needs torch+transformers+peft (install via "
                "'uv sync --extra ml'; heavy deps are cloud-only)") from e

        model_id = self.model_name or get_config().base_model
        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        # 7B bf16 LoRA fits a 24GB GPU; same loader class as train.py so the
        # adapter actually applies.
        model = AutoModelForImageTextToText.from_pretrained(
            model_id, device_map={"": 0}, torch_dtype="bfloat16",
            trust_remote_code=True)
        if self.adapter_path:
            model = PeftModel.from_pretrained(model, self.adapter_path)
            active = getattr(model, "active_adapter", None)
            print(f"[eval] PeftModel active_adapter={active!r} "
                  f"n_trainable={sum(p.numel() for p in model.parameters() if p.requires_grad)}")
            if not active:
                raise RuntimeError("PeftModel applied but no active adapter "
                                   f"({self.adapter_path})")
        model.eval()
        return model, processor


_PROVIDERS: dict[str, type[Provider]] = {
    "mock": MockProvider,
    "Qwen/Qwen3.8-2.4T-A95B": QwenFrontier,
    "deepseek-v4-flash": DeepSeekFlash,
    "openai": OpenAIVision,
    "model": ModelIDProvider,
    "local": LocalHFProvider,
}


def make_provider(model: str, adapter_path: str | None = None,
                  model_name: str | None = None) -> Provider:
    cls = _PROVIDERS.get(model)
    if cls is None:
        raise KeyError(f"unknown provider {model!r}; have {sorted(_PROVIDERS)}")
    if cls is LocalHFProvider:
        return cls(model_name=get_config().base_model, adapter_path=adapter_path)
    if cls is ModelIDProvider:
        if not model_name:
            raise ValueError("--model-name is required for provider 'model'")
        return cls(name=model_name)
    return cls()


def _is_local(model: str, adapter_path: str | None = None) -> bool:
    return model == "local" or bool(adapter_path)


# --- eval --------------------------------------------------------------------

class BenchmarkInputError(ValueError):
    """Malformed benchmark input or checkpoint rows, with file/line context."""

    def __init__(self, problem: str, path: str | Path | None = None,
                 line: int | None = None):
        self.path = None if path is None else str(path)
        self.line = line
        self.problem = problem
        where = self.path or "benchmark input"
        if line is not None:
            where += f":{line}"
        super().__init__(f"{where}: {problem}")


def _read_jsonl_objects(path: Path) -> list[tuple[dict, int]]:
    rows: list[tuple[dict, int]] = []
    if not path.exists():
        return rows
    for lineno, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as e:
            raise BenchmarkInputError(
                f"malformed JSON ({e.msg})", path, lineno) from e
        if not isinstance(row, dict):
            raise BenchmarkInputError(
                f"JSONL row is {type(row).__name__}, not an object", path, lineno)
        rows.append((row, lineno))
    return rows


def _load_tasks_jsonl(path: Path) -> list:
    """Validated task objects, with file/line context for input defects."""
    if not path.exists():
        raise BenchmarkInputError("task file does not exist", path)
    from plumb_forge.schema import Task
    from pydantic import ValidationError
    tasks = []
    for row, lineno in _read_jsonl_objects(path):
        try:
            tasks.append(Task.model_validate(row))
        except ValidationError as e:
            raise BenchmarkInputError(
                f"invalid task row ({e})", path, lineno) from e
    return tasks


def _score_task(task, model: str, img_bytes: bytes, adapter_path: str | None = None,
                post=None, model_name: str | None = None) -> tuple[str, VerdictOut | None]:
    provider = make_provider(model, adapter_path=adapter_path, model_name=model_name)
    if isinstance(provider, APIProvider) and post is not None:
        provider._post = staticmethod(post)
    raw = provider.predict(task, img_bytes)
    return raw, parse(raw)


def _predict_one(task, model: str, img_bytes: bytes,
                 adapter_path: str | None = None) -> VerdictOut | None:
    """Seam: predict + parse; None = parse miss."""
    _, parsed = _score_task(task, model, img_bytes, adapter_path=adapter_path)
    return parsed


def _load_done_ids(out: Path, expected_ids: set[str] | None = None) -> set[str]:
    done: set[str] = set()
    for row, lineno in _read_jsonl_objects(out):
        tid = row.get("task_id")
        if not isinstance(tid, str) or not tid:
            raise BenchmarkInputError(
                "checkpoint row has no non-empty string task_id", out, lineno)
        if tid in done:
            raise BenchmarkInputError(
                f"duplicate checkpoint task_id {tid!r}; refusing to choose one "
                "row silently", out, lineno)
        if expected_ids is not None and tid not in expected_ids:
            raise BenchmarkInputError(
                f"unknown checkpoint task_id {tid!r} for this task file",
                out, lineno)
        done.add(tid)
    return done


def _require_current_version(out: Path, version: str | None = None) -> None:
    """Refuse to resume or summarize a results file whose rows were scored
    under another benchmark version, or carry no version stamp. Without this
    a file started under v0.1 gold and resumed under v0.2 mixes the two in
    one summary with no marker."""
    from plumb_forge.version import BENCHMARK_VERSION, require_current
    if not out.exists():
        return
    require_current((row for row, _ in _read_jsonl_objects(out)),
                    str(out), version or BENCHMARK_VERSION)


def run_benchmark(tasks_jsonl: Path, model: str, concurrency: int, out: Path,
                  render: str = "",
                  adapter_path: str | None = None,
                  post=None, model_name: str | None = None,
                  provider: Provider | None = None,
                  mode: str = "verdict") -> dict:
    """Score remaining tasks, appending each row as it completes (resumable).

    `mode=extract`: parse extraction JSON, run the forge oracle against
    ground-truth context, score the oracle verdict. Rows also carry
    field_accuracy (the model metric) and context-side exception labels.

    CONTRACTS §6: rows are keyed by task_id and written incrementally, so an
    interrupted run resumes cleanly. Every row carries `benchmark_version`;
    a results file with rows of another version (or unstamped rows) is
    refused. `provider` is reused across tasks.
    Returns summary/scored_now.
    """
    from plumb_forge.generate import render_app
    from plumb_forge.score import score_predictions, summarize
    from plumb_forge.version import task_rounding

    from .extract import extract_image_png

    tasks = _load_tasks_jsonl(tasks_jsonl)
    task_ids: set[str] = set()
    for t in tasks:
        if t.task_id in task_ids:
            raise BenchmarkInputError(
                f"duplicate task_id {t.task_id!r} in task input", tasks_jsonl)
        task_ids.add(t.task_id)
    # Benchmark v0.2: score against gold recomputed from the stored fields,
    # so a v0.1 task file (lossy `:g` gold figures) is not scored as-is.
    from plumb_forge.verify import regold
    try:
        n_stale = regold(tasks)
    except ValueError as e:
        raise BenchmarkInputError(str(e), tasks_jsonl) from e
    if n_stale:
        print(f"[regold] {n_stale}/{len(tasks)} stored gold verdicts were "
              "stale (pre-v0.2); scoring against recomputed gold", flush=True)
    # The version of the task file, not a constant: a position-twin (v0.3)
    # file is stamped 0.3 and cannot be resumed into a v0.2 results file.
    from plumb_forge.version import stamp, tasks_version
    BENCHMARK_VERSION = tasks_version(tasks, str(tasks_jsonl))
    _require_current_version(out, BENCHMARK_VERSION)
    remaining = [t for t in tasks if t.task_id not in _load_done_ids(out, task_ids)]
    out.parent.mkdir(parents=True, exist_ok=True)

    lock = threading.Lock()
    scored = 0

    def emit(row: dict) -> None:
        nonlocal scored
        with lock:
            with open(out, "a") as f:
                f.write(json.dumps(stamp(row, BENCHMARK_VERSION)) + "\n")
            scored += 1

    # `render` decouples the image from the scoring mode. Default keeps the
    # historical pairing (extract -> large-type view, verdict -> official
    # scan); `--render official` runs extract-then-verify against the
    # sha256-locked scan, which is what CONTRACTS.md §1 actually defines as
    # the task input.
    use_view = (render or ("view" if mode == "extract" else "official")) == "view"

    # The official scan is the identity object committed in
    # `image_payapp_sha256`, even when extract mode deliberately sends the
    # large-type view to the provider: both images are derived from the same
    # structured pay application. A mutated hash therefore means either the
    # task content or its identity claim was edited, and no inference or
    # checkpoint write may start.
    from plumb_forge.generate import _raw_pixels
    remaining_ids = {t.task_id for t in remaining}
    official_images = {}
    for t in tasks:
        img = render_app(t.payapp, t.context)
        got = hashlib.sha256(_raw_pixels(img)).hexdigest()
        if got != t.image_payapp_sha256:
            raise BenchmarkInputError(
                f"{t.task_id}: official scan sha256 mismatch "
                f"(got {got}, stored {t.image_payapp_sha256})",
                tasks_jsonl)
        if not use_view and t.task_id in remaining_ids:
            # Send the exact bytes whose raw-pixel hash was just verified,
            # not a second render that merely ought to be deterministic.
            official_images[t.task_id] = img

    def score_one(t) -> None:
        img = (extract_image_png(t.payapp, t.context) if use_view
               else official_images[t.task_id])
        if provider is not None:
            raw = provider.predict(t, img)
        else:
            raw, _ = _score_task(t, model, img, adapter_path=adapter_path,
                                 post=post, model_name=model_name)
        if mode == "extract":
            ext = parse_extraction(raw)
            if ext is None:
                score = score_predictions(t.expected, None)
                emit({
                    "task_id": t.task_id, "model": model, "mode": "extract",
                    "extracted": None, "oracle_verdict": None,
                    "field_accuracy": None, "raw": raw, "score": score,
                    "expected_types": [e.type.value for e in t.expected.exceptions],
                    "oracle_types": [],
                })
                return
            verdict = oracle_from_extraction(ext, t.context, task_rounding(t))
            emit({
                "task_id": t.task_id, "model": model, "mode": "extract",
                "extracted": ext.model_dump(),
                "oracle_verdict": verdict.model_dump(mode="json"),
                "field_accuracy": field_accuracy(ext, t.payapp),
                "field_prf": field_prf(ext, t.payapp),
                "raw": raw,
                "score": score_predictions(t.expected, verdict),
                "expected_types": [e.type.value for e in t.expected.exceptions],
                "oracle_types": [e.type.value for e in verdict.exceptions],
            })
            return
        parsed = parse(raw)
        emit({
            "task_id": t.task_id,
            "model": model,
            "predicted": parsed.model_dump() if parsed else None,
            "raw": raw,
            "score": score_predictions(t.expected, to_forge_verdict(parsed)),
        })

    if _is_local(model, adapter_path) or provider is not None:
        for t in remaining:
            score_one(t)
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            for _ in ex.map(score_one, remaining):
                pass

    rows = []
    all_scores = []
    for ln in out.read_text().splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        rows.append(rec)
        if "score" in rec and "total" in rec["score"]:
            all_scores.append(rec["score"])
    if mode == "extract":
        summary = summarize_extract(rows)
        accs = [r["field_accuracy"]["accuracy"] for r in rows
                if r.get("field_accuracy")]
        summary["field_accuracy"] = sum(accs) / len(accs) if accs else 0.0
        summary["context_side_note"] = (
            "CO_EXCEEDED and WAIVER_MISSING fire from ground-truth context, "
            "not from extraction quality")
    else:
        summary = summarize(all_scores)
    print(json.dumps({"model": model, "mode": mode,
                      "benchmark_version": BENCHMARK_VERSION,
                      "scored_now": scored, "summary": summary}, indent=2))
    return {"summary": summary, "scored_now": scored,
            "benchmark_version": BENCHMARK_VERSION}


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark eval (Makefile bench)")
    ap.add_argument("--tasks-file", required=True)
    ap.add_argument("--model", default="mock")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--out", default=None,
                    help="default: $EVAL_OUT_DIR/results.jsonl")
    ap.add_argument("--adapter-path", default=None,
                    help="LoRA adapter path for --model local")
    ap.add_argument("--model-name", default=None,
                    help="explicit model id for --model model (router providers)")
    ap.add_argument("--mode", choices=["extract", "verdict"], default="extract",
                    help="extract: transcribe then oracle; verdict: score JSON")
    ap.add_argument("--render", choices=["view", "official"], default=None,
                    help="image to score against; default pairs extract->view, "
                         "verdict->official. 'official' is the sha256-locked scan.")
    args = ap.parse_args()
    cfg = get_config()
    out = Path(args.out) if args.out else Path(cfg.eval_out_dir) / "results.jsonl"
    provider = None
    if args.model == "local" or args.adapter_path:
        provider = LocalHFProvider(
            model_name=args.model_name or cfg.base_model,
            adapter_path=args.adapter_path, mode=args.mode)
        provider._load()
    from plumb_forge.version import BenchmarkVersionError
    try:
        run_benchmark(Path(args.tasks_file), args.model, args.concurrency, out,
                      render=args.render or "",
                      adapter_path=args.adapter_path, model_name=args.model_name,
                      provider=provider, mode=args.mode)
    except (BenchmarkInputError, BenchmarkVersionError) as e:
        raise SystemExit(f"error: {e}") from None


if __name__ == "__main__":
    main()
