---
license: apache-2.0
base_model: mlx-community/Qwen3-1.7B-4bit
base_model_relation: adapter
library_name: mlx
pipeline_tag: text-generation
pretty_name: Plumb blend (precision up, verdict accuracy down)
datasets:
  - caiotheodoro/plumb
tags:
  - mlx
  - lora
  - construction
  - pay-application
  - curriculum
---

# plumb-blended

223 matched + 58 Ornith. Precision 0.374, the highest of the three arms; PASS/FLAG verdict accuracy 0.720, the lowest, and below always answering FLAG (0.770). Recall does not separate from hand-seeded. Study: [collection](https://huggingface.co/collections/caiotheodoro/plumb-6a89f2ea18c97d11b0238529).

| | |
|---|---|
| Base | [`mlx-community/Qwen3-1.7B-4bit`](https://huggingface.co/mlx-community/Qwen3-1.7B-4bit) |
| Train | 239 / 8 epochs / val loss 0.473 |
| Gold | [`caiotheodoro/plumb`](https://huggingface.co/datasets/caiotheodoro/plumb) `train_blended` |

| | sw-recall | precision | verdict acc | exact (v0.1 gold) | parse |
|---|---|---|---|---|---|
| hand-seeded | 0.318 [0.290, 0.347] | 0.308 [0.279, 0.337] | 0.771 | 0.178 | 1.000 |
| Ornith-only | 0.241 [0.214, 0.268] | 0.111 [0.098, 0.124] | 0.768 | 0.084 | 0.997 |
| **this** | **0.334 [0.306, 0.363]** | **0.374 [0.342, 0.406]** | 0.720 | **0.228** | 1.000 |

Paired over the same 1,000 tasks (`docs/PATH_A_PAIRED.json`, `make path-a`), blend minus hand-seeded is +0.016 [-0.015, 0.047] on severity-weighted recall (not separated), +0.066 [0.035, 0.097] on precision, and -0.051 [-0.072, -0.029] on PASS/FLAG verdict accuracy. Verdict accuracy is 0.771 / 0.768 / 0.720 (hand-seeded / Ornith-only / blend) against 0.770 for answering FLAG on every task: no arm separates above that floor and the blend is below it. One training run per arm; the arms differ in training-set size (223 / 58 / 281).

`exact` was scored against benchmark v0.1 gold strings, which printed money with six significant digits and rejected the true cent-exact value for 650 of 780 monetary gold figures (`docs/artifacts/FLOORS.v0.1.json`). Prediction text was not kept, so the column cannot be re-scored under benchmark v0.2 and is not comparable with it.

```python
from huggingface_hub import snapshot_download
from mlx_lm.lora import load
path = snapshot_download("caiotheodoro/plumb-blended")
model, tokenizer = load("mlx-community/Qwen3-1.7B-4bit", adapter_path=path)
```
