# cloud/ — Modal (primary) + GCP (fallback)

QLoRA SFT trainer for Qwen/Qwen3.8-27B (multimodal VL, 28B) on free credits:
**Modal primary** (`your-modal-profile`, $30/mo, L4 24GB, resumable Volume),
**GCP spot fallback** (`your-gcp-project`). See `docs/methodology.md` §5.

## Files

- `modal_train.py` — Modal app: QLoRA SFT (always 4-bit, QLoRA+AutoProcessor
  multimodal). Local entrypoint forwards `--smoke/--epochs/--data/--resume`.
  Delegates the actual training to `plumb_model.train.train` — the single
  training code path shared with `python -m plumb_model.train`.
- `modal_rlvr.py` — Modal app stub for GRPO RLVR (P4): reward wiring against
  the forge oracle; trainer body is a documented TODO.
- `Dockerfile` — lean CUDA 12.4 / Ubuntu 22.04 image: torch/transformers/peft/
  trl/accelerate/datasets/pillow/hub/bitsandbytes + pydantic + click. No
  flash-attn / unsloth / vllm (source builds, torch conflicts — not needed for
  QLoRA SFT on one L4). Installs `model`+`forge` (guarded) and resolves them
  via PYTHONPATH. CMD: `python3 -m plumb_model.train`.
- `gcp_spot.sh` — GCP spot L4 launcher. Clones the repo from `REPO_URL`
  (fail-fast if unreachable), installs lean deps + `-e model -e forge`, runs
  `python3 -m plumb_model.train`. No flash-attn/unsloth/vllm.

## Run the smoke gate (must pass before any real training)

```sh
modal run cloud/modal_train.py --smoke
```

### What the DeltaNet smoke gate must verify (methodology.md §5 gate)

1. **4-bit load without OOM** — `load_in_4bit=True` always (QLORA_BITS=4);
   never full bf16. **NOTE (2026-08-19 gate): the 28B VL model OOMs on L4
   24GB at the first training step even at 4-bit + max_length 384 + 256px
   images. Run on A100 40GB (`PLUMB_GPU=A100`, now the default) — L4 is
   viable only for very short sequences + tiny images.**
2. **PEFT wraps the DeltaNet V1 linear modules** — `LoraConfig(target_modules=
   "all-linear")` on `AutoModelForMultimodalLM`; `get_peft_model` succeeds and
   the 3-day-old Qwen3.8-27B DeltaNet tooling accepts the LoRA wrap. Fall back
   to TRL+PEFT stock or the FP8 base if this fails.
3. **A real training step runs** — `max_steps=4`, one log line, loss printed.
4. **Save→reload round-trip** — adapter saved to the Volume and reloaded with
   `PeftModel.from_pretrained`.
5. **One vision forward pass via AutoProcessor** — the dataset rows carry an
   `image` column plus chat-templated `text`; the Qwen3-VL processor tokenizes
   both. Records come from `plumb_model.train.records_from_tasks` (the same
   path as `python -m plumb_model.train`), which re-renders each task via forge
   and sha256 self-checks; a synthetic fallback exercises the vision path if no
   data is present.

A passing smoke prints `SMOKE OK`. The trainer saves to `/checkpoints/sft/final`
on the `plumb-checkpoints` Volume and logs the path. **Status: PASSED 2026-08-19
on A100** (4 steps, loss 8.11→5.43, token acc 0.40→0.52; adapter at
`plumb-checkpoints/sft/final`).

## FP8 fallback

If the DeltaNet path fails the smoke gate (known risk: it's a 3-day-old model),
switch `BASE_MODEL_FALLBACK` (`Qwen/Qwen3.8-27B-FP8`) into the config /
`BASE_MODEL` env and re-run the gate — same script, just a different base.

## Real training

```sh
modal run cloud/modal_train.py --epochs 3 --data forge/data/train.jsonl
modal run cloud/modal_train.py --resume /checkpoints/sft/checkpoint-100
```

- `forge/data/*.jsonl` is gitignored — generate it first: `make study` then
  `plumb_forge.cli split`. If the file is absent, the trainer falls back to a
  synthetic record so the smoke gate still works.
- HF_TOKEN: Modal Secret `huggingface-secret` (`required_keys=["HF_TOKEN"]`),
  falls back to empty (warns) if absent.

## GCP fallback

```sh
git remote add origin <your-repo-url> && git push -u origin main   # once
REPO_URL=<your-repo-url> HF_TOKEN=... ./cloud/gcp_spot.sh
./cloud/gcp_spot.sh --no-preemptible        # on-demand escape hatch
```

**Preemption caveat:** spot instances are reclaimed at any time and a fresh VM
has no resume — Modal's Volume is the durable, resumable path; GCP is the
budget marathon launcher. The script fails fast (before creating anything) if
the repo URL isn't reachable, and documents HF_TOKEN via instance metadata.
