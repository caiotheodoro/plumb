---
license: apache-2.0
base_model: mlx-community/Qwen3-1.7B-4bit
base_model_relation: adapter
library_name: mlx
pipeline_tag: text-generation
pretty_name: Plumb blend (constructive result)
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

223 matched + 58 Ornith. Precision 0.374. The mix I would train. Study: [collection](https://huggingface.co/collections/caiotheodoro/plumb-6a89f2ea18c97d11b0238529).

| | |
|---|---|
| Base | [`mlx-community/Qwen3-1.7B-4bit`](https://huggingface.co/mlx-community/Qwen3-1.7B-4bit) |
| Train | 239 / 8 epochs / val loss 0.473 |
| Gold | [`caiotheodoro/plumb`](https://huggingface.co/datasets/caiotheodoro/plumb) `train_blended` |

| | sw-recall | precision | exact | parse |
|---|---|---|---|---|
| hand-seeded | 0.318 [0.290, 0.347] | 0.308 [0.279, 0.337] | 0.178 | 1.000 |
| Ornith-only | 0.241 [0.214, 0.268] | 0.111 [0.098, 0.124] | 0.084 | 0.997 |
| **this** | **0.334 [0.306, 0.363]** | **0.374 [0.342, 0.406]** | **0.228** | 1.000 |

```python
from huggingface_hub import snapshot_download
from mlx_lm.lora import load
path = snapshot_download("caiotheodoro/plumb-blended")
model, tokenizer = load("mlx-community/Qwen3-1.7B-4bit", adapter_path=path)
```
