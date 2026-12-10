# cloud/ — cloud launchers and their current status

**Operating truth (2026-12-10):** training runs on AWS only (`g5.xlarge`,
A10G 24 GB), and the instance is stopped after use. Modal is a backup only
when that AWS path is unavailable. GCP is not a live fallback. The 27B/28B
multimodal plan was cut in Round 2: do not train, evaluate, quantize, or
resume that path. The current training default is
`Qwen/Qwen2.5-VL-7B-Instruct` with the extract target; the forge verifier
then emits the verdict.

This directory was **not executed for this documentation correction**. Nothing
here is a current-commit cloud operability or smoke-test claim. These scripts
can create billable cloud resources, download model weights, and write to
remote volumes or object storage. Do not run them without explicit owner
authorization, a budget, and a fresh run record.

## What each file is now

| File | Current status |
|---|---|
| `modal_train.py` | Modal backup launcher for 7B extract-target SFT. It reads `BASE_MODEL` / `BASE_MODEL_FALLBACK` with 7B defaults and delegates to `plumb_model.train`. It is not the primary training path and is untested at this commit. |
| `modal_eval.py` | Modal backup evaluation launcher for a caller-supplied adapter and task file. Untested at this commit. |
| `modal_rlvr.py` | Documented RLVR stub/scaffold, not a working trainer. |
| `modal_curriculum.py`, `modal_serve.py`, `modal_proposer_grpo.py` | Historical/provisional curriculum-proposer utilities. Any training use is subject to the same AWS-only/Modal-backup rule; they are outside `make reproduce` and untested at this commit. |
| `aws_serve.sh` | EC2 serving launcher for a curriculum proposer endpoint. It is a serving utility, not the training path, and is untested at this commit. |
| `sagemaker_eval_launch.sh`, `sagemaker_eval_start.sh` | Historical Round-1 adapter-evaluation launchers. They are not the current training or evaluation path and are untested at this commit. |
| `gcp_spot.sh` | Historical dead fallback retained for audit trail only. Do not use it as a fallback. |
| `Dockerfile` | Image definition referenced by the Modal launchers. Building or running it is untested at this commit. |

Some older in-file comments and decision entries still describe the retired
27B/28B plan or a Modal-primary/GCP-fallback arrangement. Those are historical
records, not operating instructions. When prose conflicts, `AGENTS.md`,
`docs/methodology.md` §5, and this file are the current operational documents.

## AWS training interface

There is no tested one-command AWS training launcher in this directory. The
owner-authorized AWS environment is the primary training venue; use the
current task data and `python -m plumb_model.train` there, record the exact
command, code commit, data hash, adapter output, and cost, and stop the
instance when finished. Modal may be used only as the backup described above.
Do not train on the laptop.

A smoke run is only a transport/training-stack check. It is not model evidence
and must not be described as a pass unless it was actually run at the commit
and environment being cited, with its log or artifact committed.

## Modal backup interface

Modal scripts are backup/provisional launchers, not defaults. Before any use:

1. obtain explicit owner authorization and a budget;
2. confirm the Modal image builds at the current commit;
3. run only the smallest smoke check first;
4. record app ids, logs, volume paths, model revision/hash, data hash, and
   cost; and
5. label the result with the exact commit and environment.

Until those steps happen, the correct status is **untested**, never "operable"
or "passing".

## GCP and SageMaker

GCP is historical provenance, not a live fallback. The SageMaker scripts belong
to the closed Round-1 evaluation history. Neither path has current authorization,
quota, evidence, or a maintained runbook here.

## Configuration

`.env.example` lists names and placeholders only. Copy it to `.env` locally if
needed; `.env` is gitignored. Blank endpoint or key values mean "not
configured". No endpoint key, cloud account, instance id, IP address, SSH key,
or secret belongs in the repository.
