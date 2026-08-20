"""Modal: run the real Ornith-1.5-9B curriculum proposer inside one container.

A single GPU function (mirrors cloud/modal_train.py) that loads Ornith-1.5-9B
(bf16, cached in the plumb-ornith-models Volume) and runs the whole V*D*N
proposer loop: generate -> parse Proposal -> render oracle-gated task ->
validity/frontier/novelty -> records. No web proxy — robust, one shot.

  modal run cloud/modal_curriculum.py --n 10 --base-seed 8000

The model was persisted to the Volume by cloud/modal_serve.py's _download; if
the Volume is empty this app runs the same download first.
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

MODEL_ID = os.environ.get("ORNITH_MODEL", "ornith-ai/Ornith-1.5-9B")
MAX_NEW_TOKENS = int(os.environ.get("ORNITH_MAX_TOKENS", "768"))

_HF_TOKEN = os.environ.get("HF_TOKEN", "")
HF_SECRET = modal.Secret.from_dict({"HF_TOKEN": _HF_TOKEN})

app = modal.App("plumb-curriculum")
vol = modal.Volume.from_name("plumb-ornith-models", create_if_missing=True)

_CLOUD_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _CLOUD_DIR.parent
_IGNORE = [".venv", "data", "*.egg-info", "__pycache__", ".pytest_cache"]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.4",
        "transformers>=4.56",
        "accelerate",
        "huggingface_hub",
        "pydantic>=2.7",
        "pillow>=11.0",
        "numpy>=1.26",
        "click>=8.1",
    )
    .env({"PYTHONPATH": "/workspace/forge/src:/workspace/curriculum/src"})
    .add_local_dir(_REPO_ROOT / "forge", remote_path="/workspace/forge",
                   copy=True, ignore=_IGNORE)
    .add_local_dir(_REPO_ROOT / "curriculum", remote_path="/workspace/curriculum",
                   copy=True, ignore=_IGNORE)
)

_LOCAL_MODEL = "/models/ornith-9b"


@app.function(image=image, gpu="L4", volumes={"/models": vol}, secrets=[HF_SECRET],
              timeout=60 * 60 * 2)
def propose(seeds: list[int], policy: str = "linear", rollouts: int = 8,
            pass_rate: float = 0.5) -> list[dict]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not os.path.exists(_LOCAL_MODEL):
        tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
        tok.save_pretrained(_LOCAL_MODEL)
        m = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, torch_dtype=torch.bfloat16, trust_remote_code=True)
        m.save_pretrained(_LOCAL_MODEL)

    model = AutoModelForCausalLM.from_pretrained(
        _LOCAL_MODEL, torch_dtype=torch.bfloat16,
        trust_remote_code=True, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(_LOCAL_MODEL, trust_remote_code=True)
    model.eval()

    from plumb_curriculum import policies
    from plumb_curriculum.buffer import BufferEntry, TaskBuffer
    from plumb_curriculum.proposer import (
        SYSTEM_PROMPT, USER_TEMPLATE, _format_history, _format_recent,
        parse_proposal, schema_description,
    )
    from plumb_curriculum.reward import (
        frontier_reward, novelty_reward, render, validity_reward,
    )

    buffer = TaskBuffer()
    records: list[dict] = []
    p_success = policies.POLICIES[policy]
    for seed in seeds:
        system = SYSTEM_PROMPT.format(schema=schema_description(), pass_rate=pass_rate)
        user = USER_TEMPLATE.format(
            history=_format_history([]), recent=_format_recent(
                [{"difficulty": r["proposal"]["difficulty"],
                  "injections": r["proposal"]["injections"]} for r in records[-8:]]))
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        try:
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=False)
        except TypeError:
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            out = model.generate(
                **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=True,
                temperature=0.9, top_p=0.9)
        gen = out[0][inputs["input_ids"].shape[1]:]
        text = tokenizer.decode(gen, skip_special_tokens=True)

        proposal = parse_proposal(text)
        if proposal is None:
            records.append({"valid": False, "proposal": None,
                            "rationale": f"unparseable: {text[:120]!r}"})
            continue
        proposal.seed = seed
        task = render(proposal)
        v = validity_reward(task)
        if v and task is not None:
            successes = policies.rollout_successes(task, p_success, rollouts, seed)
            d = frontier_reward(successes, rollouts)
            nn = novelty_reward(proposal, task, buffer)
            r = v * d * nn
            if r > 0:
                buffer.add(BufferEntry(proposal=proposal, task=task))
            records.append({
                "valid": True,
                "proposal": proposal.model_dump(mode="json"),
                "frontier": d, "novelty": nn, "reward": r,
                "task_id": task.task_id, "signature": task.signature,
                "successes": successes, "rollouts": rollouts,
            })
        else:
            records.append({"valid": False, "proposal": proposal.model_dump(mode="json"),
                            "rationale": "oracle gate rejected"})
        print(f"[{seed}] valid={records[-1]['valid']} "
              f"reward={records[-1].get('reward', 0):.3f}", flush=True)

    print("DONE", len(records), "records; buffer", len(buffer))
    return records


@app.local_entrypoint()
def main(n: int = 10, base_seed: int = 8000, policy: str = "linear",
         rollouts: int = 8, out: str = "data/curriculum-mlx.jsonl") -> None:
    seeds = list(range(base_seed, base_seed + n))
    print(f"launching propose(n={n}, policy={policy}, rollouts={rollouts})")
    records = propose.remote(seeds, policy=policy, rollouts=rollouts)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r in records:
            f.write(__import__("json").dumps(r) + "\n")
    valid = [r for r in records if r.get("valid")]
    kept = [r for r in records if r.get("reward", 0) > 0]
    print(f"wrote {len(records)} to {out}; valid={len(valid)} kept={len(kept)}")
    if valid:
        fh = sum(1 for r in valid if r["frontier"] >= 0.7) / len(valid)
        nn = sum(1 for r in valid if r["novelty"] >= 0.5) / len(valid)
        print(f"valid_rate={len(valid)/len(records):.3f} "
              f"frontier_hit={fh:.3f} novelty_pass={nn:.3f}")
