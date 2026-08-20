FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends \
    git python3-pip python3-venv curl && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# QLoRA SFT training deps. Deliberately NO flash-attn / unsloth / vllm: they
# compile from source (20-40min+, flaky) and conflict with the pinned torch.
RUN pip install --no-cache-dir \
    "torch>=2.6" "transformers>=4.55" "peft>=0.13" "trl>=0.16" \
    "accelerate>=1.0" "datasets>=3.0" "pillow==12.3.0" "huggingface_hub>=0.26" \
    "bitsandbytes>=0.44" "pydantic>=2.7" "click>=8.1"

# Modal inspects `python` on PATH; Ubuntu 22.04 only ships python3/pip3.
RUN ln -sf /usr/bin/python3 /usr/bin/python && ln -sf /usr/bin/pip3 /usr/bin/pip

# Qwen3 VL AutoProcessor imports Qwen3VLVideoProcessor -> needs torchvision.
RUN pip install --no-cache-dir torchvision

# Triton JIT-compiles cuda_utils.c on first forward; needs Python.h.
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-dev build-essential && rm -rf /var/lib/apt/lists/*

# model/ and forge/ are injected by modal_train.py via add_local_dir(..., copy=True)
# at /workspace/model and /workspace/forge. Resolve plumb_model/plumb_forge from
# their src/ layouts (src-layout, editable install not required).
ENV PYTHONPATH=/workspace/model/src:/workspace/forge/src:$PYTHONPATH
# Preferred once the packages are on a reachable path / remote:
#   RUN pip install --no-deps -e /workspace/model -e /workspace/forge
# (guarded so a build never fails hard on a packaging hiccup)
RUN (pip install --no-deps -e /workspace/model -e /workspace/forge \
     || echo "WARN: editable install skipped; using PYTHONPATH") \
    && true

COPY . .

CMD ["python3", "-m", "plumb_model.train"]
