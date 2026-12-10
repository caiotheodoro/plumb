---
license: apache-2.0
task_categories:
  - text-generation
language:
  - en
pretty_name: Plumb (G702 curriculum study)
tags:
  - construction
  - pay-application
  - g702
  - curriculum
  - synthetic
  - verifier-as-oracle
configs:
  - config_name: benchmark
    data_files: data/benchmark.jsonl
  - config_name: train_handseeded
    data_files: data/train_handseeded.jsonl
  - config_name: train_ornith
    data_files: data/train_ornith.jsonl
  - config_name: train_blended
    data_files: data/train_blended.jsonl
---

# Plumb

Gold tasks and the held-out eval. The study is on the [collection](https://huggingface.co/collections/caiotheodoro/plumb-6a89f2ea18c97d11b0238529).

| Config | n | What |
|---|---:|---|
| `benchmark` | 1000 | Held-out eval, seed 777. Never in train. |
| `train_handseeded` | 223 | Mix matched to the eval, including PASS. |
| `train_ornith` | 58 | Ornith-1.5 proposals that passed the oracle. |
| `train_blended` | 281 | Both of the above. |

Leakprobe vs benchmark: exact signature overlap 0 and near-duplicates 0 for all three train configs, with signatures recomputed from content. Template overlap (same exception types, state and line count as some train task) is 0.427 / 0.048 / 0.457 of benchmark tasks for hand-seeded / Ornith / blend: the split is signature-disjoint, not template-disjoint (`docs/CONTAMINATION_AUDIT.json` in the repo).

`benchmark` on the Hub is v0.1: its stored `expected` corrected figures were printed with six significant digits and reject the true cent-exact value for 650 of 780 monetary figures. The repo's scoring paths recompute gold on load (v0.2). The `exact` column below was scored against v0.1 strings.

Known defect: `Speculaing` in v0.1–v0.6 files is a misspelling of a trade name, kept so published files and digests stay reproducible; fixed from generator version v0.7 as `Specialties`.

| curriculum | train n | sw-recall | precision | exact |
|---|---:|---|---|---|
| hand-seeded | 223 | 0.318 [0.290, 0.347] | 0.308 [0.279, 0.337] | 0.178 |
| Ornith-only | 58 | 0.241 [0.214, 0.268] | 0.111 [0.098, 0.124] | 0.084 |
| blend | 281 | 0.334 [0.306, 0.363] | 0.374 [0.342, 0.406] | 0.228 |

CIs: 10k bootstrap, seed 11, per arm. Paired over the same tasks, blend minus hand-seeded is +0.016 [-0.015, 0.047] on sw-recall and +0.066 [0.035, 0.097] on precision; PASS/FLAG verdict accuracy is 0.771 / 0.768 / 0.720 against 0.770 for always answering FLAG (`docs/PATH_A_PAIRED.json`). Adapters: [`handseeded`](https://huggingface.co/caiotheodoro/plumb-handseeded) · [`ornith`](https://huggingface.co/caiotheodoro/plumb-ornith) · [`blended`](https://huggingface.co/caiotheodoro/plumb-blended). N=18 mix/error and pow-* / leaked-anchor grows are not here.

```python
from datasets import load_dataset
bench = load_dataset("caiotheodoro/plumb", "benchmark", split="train")
```

Apache-2.0. Synthetic pay applications, not real contractor filings. The task schema has no contractor, owner, worker, project-address, or personal-contact field. Operational use is decision support only and requires qualified human review, redaction/minimization review, and contestability boundaries; see `docs/DOMAIN_GOVERNANCE.md`.
