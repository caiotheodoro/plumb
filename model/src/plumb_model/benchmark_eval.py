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
import json
import logging
import os
import threading
import urllib.request
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .config import get_config
from .dataset_builder import USER_PROMPT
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
                   "MATHEMATICAL ERROR", "LINE ARITHMETIC", "MATH ERR"},
    "OVERPAYMENT": {"OVER PAYMENT", "OVERPAID", "OVER-CERTIFIED",
                    "OVERCERTIFIED", "OVER CERTIFIED", "OVER-PAYMENT"},
    "CO_EXCEEDED": {"CHANGE ORDER EXCEEDED", "CO EXCEEDED",
                    "CHANGE ORDER EXCEED", "CO EXCEED", "CHANGE ORDER",
                    "CHANGE_ORDER", "CO", "CHANGE ORDER AMOUNT"},
    "TOTAL_MISMATCH": {"TOTAL MISMATCH", "SUMMARY MISMATCH", "G702 MISMATCH",
                       "TOTALS MISMATCH", "TOTAL DOES NOT TIE", "TOTAL"},
    "RETAINAGE_ERROR": {"RETAINAGE ERROR", "RETENTION ERROR", "RETAINAGE",
                        "RETENTION", "RETAINAGE IS INCORRECT"},
    "PRIOR_PAYMENT_ERROR": {"PRIOR PAYMENT ERROR", "PRIOR PAYMENTS ERROR",
                            "CURRENT DUE ERROR", "PAYMENT DUE ERROR",
                            "PRIOR PAYMENT", "CURRENT DUE"},
    "WAIVER_MISSING": {"WAIVER MISSING", "MISSING WAIVER",
                       "LIEN WAIVER MISSING", "WAIVER", "WAIVER NOT PROVIDED"},
    "DOUBLE_COUNT": {"DOUBLE COUNT", "DOUBLE-COUNTED", "DOUBLE COUNTED",
                     "DUPLICATE LINE", "DUPLICATED LINE", "DUPLICATE",
                     "DOUBLE COUNTED LINE"},
    "PERCENT_OVERSTATED": {"PERCENT OVERSTATED", "% COMPLETE OVERSTATED",
                           "PERCENT COMPLETE OVERSTATED", "PCT OVERSTATED"},
}

_SEVERITY_ALIASES: dict[str, set[str]] = {
    "HIGH": {"HIGH", "CRITICAL"},
    "MEDIUM": {"MEDIUM", "MED", "MODERATE"},
    "LOW": {"LOW"},
}


def _norm(s: str) -> str:
    return " ".join(s.upper().split())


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

def _default_post(url: str, headers: dict, body: dict, timeout: int = 120,
                  max_retries: int = 5) -> dict:
    import time
    last = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", **headers},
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
        f = lambda v: f"{v:.2f}"  # full currency precision, no %g truncation
        lines.append("G702 APPLICATION AND CERTIFICATION FOR PAYMENT")
        lines.append(f"1. Original contract sum: {f(c.contract_sum)}")
        lines.append(f"2. Total completed + stored: {f(p.completed_stored)}")
        lines.append(f"4. Less retainage: {f(p.less_retainage)}")
        lines.append(f"6. Less prior payments: {f(p.prior_payments)}")
        lines.append(f"8. Current payment due: {f(p.current_due)}")
        lines.append(f"State: {c.state}  retainage %: {c.retainage_pct:.4f}  "
                     f"waiver coverage: {f(c.waiver_amount)}")
        lines.append("")
        lines.append("G703 SCHEDULE OF VALUES")
        for i, l in enumerate(p.lines):
            prior = c.prior_cumulative.get(l.description, 0.0)
            lines.append(
                f"{i+1}. {l.description}: contract={f(l.contract_amount)} "
                f"%complete={l.percent_complete:.4f} this-period={f(l.this_period)} "
                f"cumulative={f(l.cumulative)} balance={f(l.balance)} "
                f"prior-cumulative={f(prior)}")
        lines.append("")
        for co in c.change_orders:
            lines.append(f"Change order {co.number}: approved={f(co.approved_amount)} "
                         f"applied={f(co.applied_amount)}")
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

    def __init__(self, model_name: str | None = None, adapter_path: str | None = None):
        self.model_name = model_name
        self.adapter_path = adapter_path
        self._pipe = None

    def predict(self, task, img_bytes: bytes) -> str:
        if self._pipe is None:
            self._pipe = self._load()
        model, processor = self._pipe
        from plumb_forge.schema import Task
        t = task if isinstance(task, Task) else Task.model_validate(task)
        img = self._to_pil(img_bytes)
        # Match the SFT message format (train.py make_dataset): the user
        # message is `system + "\n\n" + user_text`. TRL's vision collator
        # injects the image as a multimodal content item so the Qwen3-VL
        # chat template emits <|image_pad|> in the text (which the processor
        # later fills with the vision features). Reproduce exactly that:
        # content = [{type:image}, {type:text, text: prompt}] + images=[img].
        prompt = SYSTEM_PROMPT + "\n\n" + USER_PROMPT
        messages = [
            {"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ]},
        ]
        text = processor.apply_chat_template(messages, tokenize=False,
                                             add_generation_prompt=True)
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
            import torch
            from transformers import (AutoModelForMultimodalLM,
                                      AutoProcessor, BitsAndBytesConfig)
            from peft import PeftModel
        except ImportError as e:
            raise NotImplementedError(
                "LocalHFProvider needs torch+transformers+peft (install via "
                "'uv sync --extra ml'; heavy deps are cloud-only)") from e

        model_id = self.model_name or "Qwen/Qwen3.8-27B"
        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        # 4-bit inference: the 28B VL model is ~54GB in bf16, which does not
        # fit even an A100 40GB; NF4 keeps it ~14GB and inference on-device.
        # Use AutoModelForMultimodalLM — the SAME loader class as training —
        # so PeftModel.from_pretrained applies onto an identical architecture
        # and the LoRA actually takes effect (a class mismatch can no-op it).
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype="bfloat16",
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForMultimodalLM.from_pretrained(
            model_id, device_map="auto", quantization_config=bnb,
            torch_dtype="bfloat16", trust_remote_code=True)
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
        return object()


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


def _load_done_ids(out: Path) -> set[str]:
    done: set[str] = set()
    if not out.exists():
        return done
    for line in out.read_text().splitlines():
        if line.strip():
            done.add(json.loads(line)["task_id"])
    return done


def run_benchmark(tasks_jsonl: Path, model: str, concurrency: int, out: Path,
                  adapter_path: str | None = None,
                  post=None, model_name: str | None = None,
                  provider: Provider | None = None) -> dict:
    """Score remaining tasks, appending each row as it completes (resumable).

    CONTRACTS §6: rows are keyed by task_id and written incrementally, so an
    interrupted run resumes cleanly. `provider` (a pre-built LocalHFProvider)
    is reused across tasks — critical for local inference, where rebuilding the
    28B VLM per task would reload ~14GB each time. Returns summary/scored_now.
    """
    from plumb_forge.generate import render_app
    from plumb_forge.schema import Task
    from plumb_forge.score import score_predictions, summarize

    tasks = [Task.model_validate_json(ln) for ln in
             tasks_jsonl.read_text().splitlines() if ln.strip()]
    remaining = [t for t in tasks if t.task_id not in _load_done_ids(out)]
    out.parent.mkdir(parents=True, exist_ok=True)

    lock = threading.Lock()
    scored = 0

    def emit(row: dict) -> None:
        nonlocal scored
        with lock:
            with open(out, "a") as f:
                f.write(json.dumps(row) + "\n")
            scored += 1

    def score_one(t) -> None:
        img = render_app(t.payapp, t.context)
        if provider is not None:
            raw = provider.predict(t, img)
            parsed = parse(raw)
        else:
            raw, parsed = _score_task(t, model, img, adapter_path=adapter_path,
                                      post=post, model_name=model_name)
        emit({
            "task_id": t.task_id,
            "model": model,
            "predicted": parsed.model_dump() if parsed else None,
            "raw": raw,
            "score": score_predictions(t.expected, to_forge_verdict(parsed)),
        })

    if _is_local(model, adapter_path):
        for t in remaining:
            score_one(t)
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            for _ in ex.map(score_one, remaining):
                pass

    all_scores = []
    for ln in out.read_text().splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        if "score" in rec and "total" in rec["score"]:
            all_scores.append(rec["score"])
    summary = summarize(all_scores)
    print(json.dumps({"model": model, "scored_now": scored, "summary": summary},
                     indent=2))
    return {"summary": summary, "scored_now": scored}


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
    args = ap.parse_args()
    cfg = get_config()
    out = Path(args.out) if args.out else Path(cfg.eval_out_dir) / "results.jsonl"
    run_benchmark(Path(args.tasks_file), args.model, args.concurrency, out,
                  adapter_path=args.adapter_path, model_name=args.model_name)


if __name__ == "__main__":
    main()
