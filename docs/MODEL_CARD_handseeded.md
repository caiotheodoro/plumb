---
license: apache-2.0
base_model: mlx-community/Qwen3-1.7B-4bit
base_model_relation: adapter
library_name: mlx
pipeline_tag: text-generation
pretty_name: Plumb hand-seeded (control)
datasets:
  - caiotheodoro/plumb
tags:
  - mlx
  - lora
  - construction
  - pay-application
  - curriculum
---

# plumb-handseeded

Control. 223 tasks matched to the eval mix, including PASS. Study: [collection](https://huggingface.co/collections/caiotheodoro/plumb-6a89f2ea18c97d11b0238529).

| | |
|---|---|
| Base | [`mlx-community/Qwen3-1.7B-4bit`](https://huggingface.co/mlx-community/Qwen3-1.7B-4bit) |
| Train | 190 / 8 epochs / val loss 0.486 |
| Gold | [`caiotheodoro/plumb`](https://huggingface.co/datasets/caiotheodoro/plumb) `train_handseeded` |

| | sw-recall | precision | exact | parse |
|---|---|---|---|---|
| **this** | **0.318 [0.290, 0.347]** | 0.308 [0.279, 0.337] | 0.178 | 1.000 |
| Ornith-only | 0.241 [0.214, 0.268] | 0.111 [0.098, 0.124] | 0.084 | 0.997 |
| blend | 0.334 [0.306, 0.363] | 0.374 [0.342, 0.406] | 0.228 | 1.000 |

```python
from huggingface_hub import snapshot_download
from mlx_lm.lora import load
path = snapshot_download("caiotheodoro/plumb-handseeded")
model, tokenizer = load("mlx-community/Qwen3-1.7B-4bit", adapter_path=path)
```
