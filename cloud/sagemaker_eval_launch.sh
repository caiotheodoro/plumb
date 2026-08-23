#!/usr/bin/env bash
# Launch the Plumb Round-1 adapter eval as a SageMaker training job on
# ml.g5.12xlarge (4x A10G, 96GB total) — bypasses the EC2 vCPU quota wall
# (SageMaker instance quotas are a separate pool). Mirrors specula's
# sagemaker_dpo_launch.sh.
#
#   ./cloud/sagemaker_eval_launch.sh
#   MAX_TASKS=100 ./cloud/sagemaker_eval_launch.sh
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
REGION=${AWS_REGION:-us-east-1}
export AWS_DEFAULT_REGION=$REGION
BUCKET=${AWS_BUCKET:-plumb-grpo-${ACCOUNT}}
PREFIX=${AWS_PREFIX:-plumb}
NAME=${SM_NAME:-plumb-eval-$(date +%m%d-%H%M%S)}
ITYPE=${SM_INSTANCE:-ml.g5.12xlarge}
MAX_TASKS=${MAX_TASKS:-1000}
ADAPTER_NAME=${ADAPTER_NAME:-sft-r1-final}
ADAPTER_SRC=${ADAPTER_SRC:-${ROOT}/adapters/${ADAPTER_NAME}}
ROLE_ARN=${SM_ROLE_ARN:-arn:aws:iam::${ACCOUNT}:role/specula-grpo-sagemaker}
# torch 2.7.1 DLC (torch>=2.6 floor for the stack, matches specula's pattern).
IMAGE=${SM_IMAGE:-763104351884.dkr.ecr.${REGION}.amazonaws.com/huggingface-pytorch-training:2.7.1-transformers4.55.0-gpu-py312-cu128-ubuntu22.04}
MAX_RUNTIME=${MAX_RUNTIME:-10800}  # 3h

quota=$(aws service-quotas get-service-quota --region "$REGION" --service-code sagemaker \
  --quota-code L-C6383286 --query Quota.Value --output text)
if [ "${quota%.*}" -lt 1 ]; then
  echo "ml.g5.12xlarge for training job usage quota is ${quota} in ${REGION}." >&2
  exit 2
fi

if [ ! -f "${ADAPTER_SRC}/adapter_model.safetensors" ]; then
  echo "adapter missing at ${ADAPTER_SRC} (set ADAPTER_SRC)" >&2
  exit 1
fi
if [ ! -s "${ROOT}/forge/data/benchmark.jsonl" ]; then
  echo "missing ${ROOT}/forge/data/benchmark.jsonl" >&2
  exit 1
fi

if ! aws s3api head-bucket --bucket "$BUCKET" 2>/dev/null; then
  aws s3api create-bucket --bucket "$BUCKET" --region "$REGION"
  aws s3api put-bucket-encryption --bucket "$BUCKET" --server-side-encryption-configuration \
    '{"Rules":[{"ApplyServerSideEncryptionByDefault":{"SSEAlgorithm":"AES256"}}]}'
  aws s3api put-public-access-block --bucket "$BUCKET" --public-access-block-configuration \
    BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
fi

TAR=/tmp/plumb-src.tgz
tar -C "$ROOT" --exclude .venv --exclude .git --exclude __pycache__ \
  --exclude '*.pyc' --exclude .pytest_cache --exclude .env --exclude '.env.*' \
  --exclude '*.jsonl' --exclude forge/data --exclude adapters \
  -czf "$TAR" model/src forge/src
aws s3 cp "$TAR" "s3://${BUCKET}/${PREFIX}/plumb-src.tgz"
aws s3 cp "${ROOT}/forge/data/benchmark.jsonl" "s3://${BUCKET}/${PREFIX}/benchmark.jsonl"
aws s3 sync "$ADAPTER_SRC" "s3://${BUCKET}/${PREFIX}/${ADAPTER_NAME}/"
aws s3 cp "${ROOT}/cloud/sagemaker_eval_start.sh" "s3://${BUCKET}/${PREFIX}/sagemaker_eval_start.sh"

DL_SCRIPT="import boto3;boto3.client('s3').download_file('${BUCKET}','${PREFIX}/sagemaker_eval_start.sh','/tmp/s.sh')"
CFG=/tmp/plumb-eval-job.json
python3 - "$CFG" <<PY
import json, sys
cfg = {
    "TrainingJobName": "${NAME}",
    "AlgorithmSpecification": {
        "TrainingImage": "${IMAGE}",
        "TrainingInputMode": "File",
        "EnableSageMakerMetricsTimeSeries": False,
    },
    "RoleArn": "${ROLE_ARN}",
    "InputDataConfig": [{
        "ChannelName": "benchmark",
        "DataSource": {
            "S3DataSource": {
                "S3DataType": "S3Prefix",
                "S3Uri": "s3://${BUCKET}/${PREFIX}/",
                "S3DataDistributionType": "FullyReplicated",
            }
        },
    }],
    "OutputDataConfig": {
        "S3OutputPath": "s3://${BUCKET}/${PREFIX}/sagemaker-out/",
    },
    "ResourceConfig": {
        "InstanceType": "${ITYPE}",
        "InstanceCount": 1,
        "VolumeSizeInGB": 120,
    },
    "StoppingCondition": {"MaxRuntimeInSeconds": ${MAX_RUNTIME}},
    "Environment": {
        "BUCKET": "${BUCKET}",
        "PREFIX": "${PREFIX}",
        "MAX_TASKS": "${MAX_TASKS}",
        "ADAPTER_NAME": "${ADAPTER_NAME}",
        "SM_CHANNEL_BENCHMARK": "s3://${BUCKET}/${PREFIX}/",
    },
}
json.dump(cfg, open(sys.argv[1], "w"), indent=2)
PY

echo "launching $NAME ($ITYPE, max_tasks=$MAX_TASKS, adapter=$ADAPTER_NAME)"
aws sagemaker create-training-job --cli-input-json "file://${CFG}"
echo "job: $NAME"
echo "watch: aws sagemaker describe-training-job --training-job-name $NAME"