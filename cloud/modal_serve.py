"""Modal app: serve Ornith-1.5-9B over an OpenAI-compatible endpoint for the
curriculum proposer (cloud/modal_serve.py).

Runs on an L4 (24GB) — Ornith-1.5-9B fits in bf16 (~18GB). The model is
downloaded once into a Modal Volume so cold starts are fast and the ~$2 credit
is spent on serving, not re-downloading.

Serve (dev endpoint, prints a URL):
  modal serve cloud/modal_serve.py

Then run the spike from the laptop:
  uv run python -m plumb_curriculum.cli propose \
    --backend http --base-url <URL>/v1 --model ornith-9b --n 10

Response shape matches the HttpProposer expectation:
  {"choices": [{"message": {"content": "<json>"}}]}
"""

from __future__ import annotations

import os

import modal

MODEL_ID = os.environ.get("ORNITH_MODEL", "ornith-ai/Ornith-1.5-9B")
SERVED_MODEL = "ornith-9b"
MAX_NEW_TOKENS = int(os.environ.get("ORNITH_MAX_TOKENS", "768"))

_HF_TOKEN = os.environ.get("HF_TOKEN", "")
HF_SECRET = modal.Secret.from_dict({"HF_TOKEN": _HF_TOKEN})

app = modal.App("plumb-serve-ornith")
vol = modal.Volume.from_name("plumb-ornith-models", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.4",
        "transformers>=4.56",
        "accelerate",
        "huggingface_hub",
        "fastapi",
        "uvicorn",
        "numpy",
    )
)

_LOCAL_MODEL = "/models/ornith-9b"


def _download() -> None:
    """Persist the model into the Volume once (fast on Modal's network)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    tok.save_pretrained(_LOCAL_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, trust_remote_code=True)
    model.save_pretrained(_LOCAL_MODEL)
    print("model persisted to", _LOCAL_MODEL)


image = image.run_function(
    _download, secrets=[HF_SECRET], volumes={"/models": vol}, timeout=60 * 60)


@app.cls(gpu="L4", image=image, volumes={"/models": vol}, secrets=[HF_SECRET],
         timeout=60 * 60)
class OrnithServer:
    @modal.enter()
    def _load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model = AutoModelForCausalLM.from_pretrained(
            _LOCAL_MODEL, torch_dtype=torch.bfloat16,
            trust_remote_code=True, device_map="auto")
        self.tokenizer = AutoTokenizer.from_pretrained(
            _LOCAL_MODEL, trust_remote_code=True)
        self.model.eval()
        print("loaded", _LOCAL_MODEL)

    def _complete(self, body: dict) -> str:
        import torch

        messages = body.get("messages") or []
        max_tokens = int(body.get("max_tokens", MAX_NEW_TOKENS))
        temperature = float(body.get("temperature", 0.9))
        try:
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=False)
        except TypeError:
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            out = self.model.generate(
                **inputs, max_new_tokens=max_tokens, do_sample=True,
                temperature=temperature, top_p=0.9)
        gen = out[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(gen, skip_special_tokens=True)

    @modal.web_server(port=8000, startup_timeout=300)
    def _app(self):
        import uvicorn
        from fastapi import FastAPI, Request
        from fastapi.responses import JSONResponse

        web_app = FastAPI()

        @web_app.post("/v1/chat/completions")
        async def chat(req: Request) -> JSONResponse:
            body = await req.json()
            text = self._complete(body)
            return JSONResponse({"choices": [{"message": {"content": text}}]})

        @web_app.get("/health")
        async def health() -> dict:
            return {"ok": True, "model": SERVED_MODEL}

        uvicorn.run(web_app, host="0.0.0.0", port=8000, log_level="warning")


@app.local_entrypoint()
def main() -> None:
    print("serving", MODEL_ID, "as", SERVED_MODEL,
          "— run `modal serve cloud/modal_serve.py` for the URL")
