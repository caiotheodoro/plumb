#!/usr/bin/env bash
# SageMaker eval entry for Plumb: loads the Round-1 SFT adapter on
# g5.12xlarge (4x A10G = 96GB total) via the 28B VLM, scores the held-out
# benchmark, uploads results to S3. Mirrors specula's sagemaker_dpo_start.sh
# pattern (source + adapter + data pulled from S3 at job start).
set -euxo pipefail
export BUCKET=${BUCKET:?set BUCKET}
export PREFIX=${PREFIX:-plumb}
export MAX_TASKS=${MAX_TASKS:-1000}
export ADAPTER_NAME=${ADAPTER_NAME:-sft-r1-final}
export BASE_MODEL=${BASE_MODEL:-Qwen/Qwen3.8-27B}
export AWS_DEFAULT_REGION=${AWS_DEFAULT_REGION:-us-east-1}
export HF_HOME=/opt/ml/hf-cache
export PYTHONUNBUFFERED=1
export PYTHONPATH=/opt/plumb/model/src:/opt/plumb/forge/src
mkdir -p /opt/plumb /opt/plumb/forge/data /opt/plumb-ckpts "$HF_HOME" /opt/ml/model

python3 - <<PY
import os, boto3
b = os.environ["BUCKET"]
p = os.environ["PREFIX"]
adapter = os.environ["ADAPTER_NAME"]
s3 = boto3.client("s3")
s3.download_file(b, f"{p}/plumb-src.tgz", "/tmp/plumb-src.tgz")
s3.download_file(b, f"{p}/benchmark.jsonl", "/opt/plumb/forge/data/benchmark.jsonl")
paginator = s3.get_paginator("list_objects_v2")
for page in paginator.paginate(Bucket=b, Prefix=f"{p}/{adapter}/"):
    for obj in page.get("Contents", []):
        key = obj["Key"]
        if key.endswith("/"):
            continue
        dest = "/opt/plumb-ckpts/" + key[len(p)+1:]
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        s3.download_file(b, key, dest)
print("s3 download ok")
PY

tar -C /opt/plumb -xzf /tmp/plumb-src.tgz
python3 -m pip install --upgrade pip
# Mirror cloud/Dockerfile's unbounded resolution (transformers 5.x / trl
# 1.10 collate VLM rows correctly). DLC torch 2.7.1 satisfies all floors.
python3 -m pip install "torch>=2.6" "transformers>=4.55" "trl>=0.16" \
  "peft>=0.13" "accelerate>=1.0" "datasets>=3.0" "bitsandbytes>=0.44" \
  "pillow" "pydantic>=2.7" "click>=8.1" "torchvision"
python3 -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))"

cd /opt/plumb
python3 - <<PY
import os, sys
from pathlib import Path
sys.path.insert(0, "/opt/plumb/model/src")
sys.path.insert(0, "/opt/plumb/forge/src")
from plumb_model.benchmark_eval import LocalHFProvider, run_benchmark

adapter = os.environ["ADAPTER_NAME"]
max_tasks = int(os.environ["MAX_TASKS"])
tasks = Path("/opt/plumb/forge/data/benchmark.jsonl")
lines = tasks.read_text().splitlines()
if max_tasks and max_tasks > 0:
    lines = lines[:max_tasks]
sample = Path("/tmp/bench_subset.jsonl")
sample.write_text("\n".join(lines) + "\n")

provider = LocalHFProvider(model_name=os.environ["BASE_MODEL"],
                           adapter_path=f"/opt/plumb-ckpts/{adapter}")
provider._load()
run_benchmark(sample, "local", concurrency=1,
              out=Path("/opt/ml/model/results.jsonl"),
              adapter_path=f"/opt/plumb-ckpts/{adapter}", provider=provider)
print("EVAL DONE")
PY

python3 - <<'PY'
import os, boto3
from pathlib import Path
b = os.environ["BUCKET"]
p = os.environ["PREFIX"]
s3 = boto3.client("s3")
root = Path("/opt/ml/model")
for f in root.rglob("*"):
    if f.is_file():
        key = f"{p}/sagemaker-out/{f.relative_to(root)}"
        s3.upload_file(str(f), b, key)
        print("uploaded", key)
PY