"""Modal: GRPO the Ornith-1.5-9B proposer on R_task = V * D * N (P1).

Loads Ornith-1.5-9B in 4-bit QLoRA (model cached on the plumb-ornith-models
Volume), samples G proposals per training prompt, scores each via the
curriculum pipeline (parse -> render -> oracle gate -> frontier rollouts ->
buffer novelty), computes group-normalized advantages (DAPO decoupled clip,
methodology §3.2), and takes a LoRA step. Then evaluates the BASE vs TRAINED
proposer on the same held-out seeds so the lift is measured in one container.

  modal run cloud/modal_proposer_grpo.py --smoke            # tiny validation
  modal run cloud/modal_proposer_grpo.py --max-steps 12 --g 8

Reward: plumb_curriculum.grpo_reward.proposal_reward (R_task). Rollouts for the
D term use the placeholder `linear` policy until the object-level policy exists
in P2.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal

MODEL_ID = os.environ.get("ORNITH_MODEL", "ornith-ai/Ornith-1.5-9B")
MAX_NEW_TOKENS = int(os.environ.get("ORNITH_MAX_TOKENS", "200"))
LOSS_TOKENS = int(os.environ.get("ORNITH_LOSS_TOKENS", "160"))
GPU = os.environ.get("PLUMB_GPU", "A100")  # L4 OOMs on 9B LoRA training (2026-08-20)
# 4-bit training: off for qwen3_5 (upstream training bug, 2026-08-20), on for
# plain Qwen3 (clean bitsandbytes path).
QUANT = os.environ.get("PROPOSER_QUANT", "0") == "1"

_HF_TOKEN = os.environ.get("HF_TOKEN", "")
HF_SECRET = modal.Secret.from_dict({"HF_TOKEN": _HF_TOKEN})

app = modal.App("plumb-proposer-grpo")
vol = modal.Volume.from_name("plumb-ornith-models", create_if_missing=True)
ckpt = modal.Volume.from_name("plumb-checkpoints", create_if_missing=True)

_CLOUD_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _CLOUD_DIR.parent
_IGNORE = [".venv", "data", "*.egg-info", "__pycache__", ".pytest_cache"]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.6",
        "transformers>=4.55",
        "peft>=0.13",
        "accelerate>=1.0",
        "bitsandbytes>=0.44",
        "pydantic>=2.7",
        "pillow>=11.0",
        "numpy>=1.26",
        "click>=8.1",
    )
    .env({"PYTHONPATH": "/workspace/forge/src:/workspace/curriculum/src",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir(_REPO_ROOT / "forge", remote_path="/workspace/forge",
                   copy=True, ignore=_IGNORE)
    .add_local_dir(_REPO_ROOT / "curriculum", remote_path="/workspace/curriculum",
                   copy=True, ignore=_IGNORE)
)

_LOCAL_MODEL = "/models/" + MODEL_ID.replace("/", "--")


def _training_prompts() -> list[str]:
    from plumb_curriculum.proposer import (
        SYSTEM_PROMPT, USER_TEMPLATE, _format_history, _format_recent,
        schema_description,
    )
    out = []
    for pass_rate in (0.3, 0.5, 0.7):
        system = SYSTEM_PROMPT.format(schema=schema_description(), pass_rate=pass_rate)
        for recent in ([], [{"difficulty": 0.6, "injections": ["MATH_ERROR"]}]):
            user = USER_TEMPLATE.format(history=_format_history([]),
                                        recent=_format_recent(recent))
            out.append([{"role": "system", "content": system},
                        {"role": "user", "content": user}])
    return out


def _eval_prompt() -> list[dict]:
    from plumb_curriculum.proposer import (
        SYSTEM_PROMPT, USER_TEMPLATE, _format_history, _format_recent,
        schema_description,
    )
    system = SYSTEM_PROMPT.format(schema=schema_description(), pass_rate=0.5)
    user = USER_TEMPLATE.format(history=_format_history([]), recent=_format_recent([]))
    return [{"role": "system", "content": system},
            {"role": "user", "content": user}]


@app.function(image=image, gpu=GPU, volumes={"/models": vol, "/checkpoints": ckpt},
              secrets=[HF_SECRET], timeout=60 * 60 * 4)
def grpo(max_steps: int, g: int, lr: float, inner_epochs: int,
         policy: str, rollouts: int, eval_seeds: list[int],
         prompts_limit: int = 0, model: str = "") -> dict:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from plumb_curriculum.buffer import TaskBuffer
    from plumb_curriculum.grpo import group_advantages, grpo_loss_torch
    from plumb_curriculum.grpo_reward import score_completions

    model_id = model or MODEL_ID
    local_model = "/models/" + model_id.replace("/", "--")
    if not os.path.exists(local_model):
        tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        tok.save_pretrained(local_model)
        m = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, trust_remote_code=True)
        m.save_pretrained(local_model)

    # bf16 LoRA. 4-bit when PROPOSER_QUANT=1 (clean path for plain Qwen3);
    # qwen3_5 (Ornith-1.5) trains neither 4-bit nor bf16 on this transformers
    # (upstream linear_attn batch-0 bug, 2026-08-20).
    load_kwargs = dict(torch_dtype=torch.bfloat16, trust_remote_code=True,
                       device_map="auto")
    if QUANT:
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(local_model, **load_kwargs)
    tokenizer = AutoTokenizer.from_pretrained(local_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    lora = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
                      target_modules="all-linear", task_type="CAUSAL_LM",
                      use_rslora=True)
    model = get_peft_model(model, lora)
    # use_cache stays True for fast generation; the loss forward disables it
    # per-call (see _logprobs).

    prompts = _training_prompts()
    if prompts_limit > 0:
        prompts = prompts[:prompts_limit]
    buffer = TaskBuffer()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    stats = {"steps": 0, "mean_reward": 0.0, "valid_rate": 0.0}

    def _logprobs(input_ids: torch.Tensor, gen_start: int,
                  detached: bool) -> torch.Tensor:
        """Per-token log-probs of the generated tokens [B, gen_len].

        detached=True -> no_grad (behavior/old policy); detached=False -> keeps
        gradient flow (current policy) for backprop.

        Pass explicit position_ids + attention_mask: qwen3_5 keeps a stale
        `self.rope_deltas` from the previous generation batch, so a bare
        input_ids forward computes `repeat_interleave(batch // stale_batch)`
        -> empty position_ids -> linear_attn 0-element reshape crash
        (2026-08-20). Text-only model -> plain arange positions.
        """
        b, s = input_ids.shape
        position_ids = torch.arange(s, device=input_ids.device,
                                    dtype=torch.long).unsqueeze(0).expand(b, -1)
        attention_mask = torch.ones(b, s, device=input_ids.device,
                                    dtype=torch.long)
        if detached:
            with torch.no_grad():
                out = model(input_ids=input_ids, attention_mask=attention_mask,
                            position_ids=position_ids, use_cache=True)
        else:
            out = model(input_ids=input_ids, attention_mask=attention_mask,
                        position_ids=position_ids, use_cache=True)
        logits = out.logits[:, gen_start - 1: -1, :]
        lp = logits.log_softmax(dim=-1)
        targets = input_ids[:, gen_start:]
        return lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

    def _generate(prompt_msgs: list[dict], n: int, seed_base: int):
        torch.manual_seed(seed_base)
        try:
            prompt = tokenizer.apply_chat_template(
                prompt_msgs, tokenize=False, add_generation_prompt=True,
                enable_thinking=False)
        except TypeError:
            prompt = tokenizer.apply_chat_template(
                prompt_msgs, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        prompt_len = inputs["input_ids"].shape[1]
        out = model.generate(
            **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=True,
            temperature=0.9, top_p=0.9, use_cache=True,
            pad_token_id=tokenizer.pad_token_id)
        texts = tokenizer.batch_decode(out[:, prompt_len:], skip_special_tokens=True)
        return out, prompt_len, texts

    # --- eval BASE proposer on held-out seeds ---
    def _eval(tag: str) -> dict:
        ebuf = TaskBuffer()
        rewards, valids, frontiers, novelties = [], 0, 0, 0
        recs = []
        for seed in eval_seeds:
            out, plen, texts = _generate(_eval_prompt(), 1, seed)
            rs, recs_i = score_completions([texts[0]], ebuf, seeds=[seed],
                                           policy=policy, rollouts=rollouts)
            r = rs[0]
            rewards.append(r)
            print(f"[{tag} seed {seed}] reward={r:.3f}", flush=True)
            if recs_i[0] is not None:
                valids += 1
                if recs_i[0].frontier >= 0.7:
                    frontiers += 1
                if recs_i[0].novelty >= 0.5:
                    novelties += 1
                recs.append(recs_i[0].model_dump(mode="json"))
        n = len(eval_seeds)
        d = {"tag": tag, "n": n, "valid_rate": valids / n,
             "frontier_hit": frontiers / n, "novelty_pass": novelties / n,
             "mean_reward": sum(rewards) / n, "records": recs}
        print(json.dumps(d), flush=True)
        return d

    base_eval = _eval("base")

    # --- GRPO loop ---
    for step in range(max_steps):
        step_loss = 0.0
        n_loss = 0
        for pi, prompt_msgs in enumerate(prompts):
            seed_base = 100_000 + step * 100 + pi * 10
            out, plen, texts = _generate(prompt_msgs, g, seed_base)
            seeds = list(range(seed_base, seed_base + g))
            rewards, _ = score_completions(texts, buffer, seeds=seeds,
                                           policy=policy, rollouts=rollouts)
            adv = group_advantages(rewards)
            # Per-completion loss (batch 1, sequence truncated to the first
            # LOSS_TOKENS generated tokens): the 4-bit backward on the full 9B
            # is memory-heavy; the proposal JSON's key fields come first.
            for ci in range(g):
                seq = out[ci:ci + 1][:, :plen + LOSS_TOKENS]
                for _ in range(inner_epochs):
                    new_lp = _logprobs(seq, plen, detached=False)
                    old_lp = new_lp.detach()
                    loss = grpo_loss_torch(new_lp, old_lp, [adv[ci]])
                    loss.backward()
                    step_loss += loss.item()
                    n_loss += 1
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()
        stats["steps"] = step + 1
        stats["mean_reward"] = step_loss / max(1, n_loss)
        print(f"[step {step+1}/{max_steps}] loss={stats['mean_reward']:.4f} "
              f"buffer={len(buffer)}", flush=True)

    adapter_path = "/checkpoints/proposer-grpo"
    model.save_pretrained(adapter_path)
    ckpt.commit()
    trained_eval = _eval(None, "trained")
    return {"base": base_eval, "trained": trained_eval,
            "adapter": adapter_path, "steps": max_steps, "buffer_size": len(buffer)}


@app.local_entrypoint()
def main(smoke: bool = False, max_steps: int = 12, g: int = 8,
         lr: float = 2e-5, inner_epochs: int = 1, policy: str = "linear",
         rollouts: int = 8, n_eval: int = 8, prompts_limit: int = 0,
         model: str = "") -> None:
    if smoke:
        max_steps, g, inner_epochs, prompts_limit = 1, 4, 1, 2
        print("SMOKE: max_steps=1 g=4 prompts_limit=2")
    print(f"model={model or MODEL_ID} quant={QUANT} gpu={GPU}")
    eval_seeds = list(range(20_000, 20_000 + n_eval))
    result = grpo.remote(max_steps=max_steps, g=g, lr=lr, inner_epochs=inner_epochs,
                         policy=policy, rollouts=rollouts, eval_seeds=eval_seeds,
                         prompts_limit=prompts_limit, model=model)
    b, t = result["base"], result["trained"]
    print("=== LIFT ===")
    for m in ("valid_rate", "frontier_hit", "novelty_pass", "mean_reward"):
        print(f"{m}: base={b[m]:.3f} trained={t[m]:.3f} "
              f"delta={t[m]-b[m]:+.3f}")
    print("adapter:", result["adapter"])
