#!/usr/bin/env bash
# Launch an EC2 instance that SERVES Ornith-1.5 (9B by default) over an
# OpenAI-compatible endpoint for the curriculum proposer, then drive the spike
# from the laptop through an SSM port-forward tunnel (no public exposure).
#
# Usage:
#   ./cloud/aws_serve.sh                       # g6.xlarge, ornith-ai/Ornith-1.5-9B
#   MODEL=ornith-ai/Ornith-1.5-9B ITYPE=g6.xlarge ./cloud/aws_serve.sh
#   DRY=1 ./cloud/aws_serve.sh                 # print what would run, don't launch
#
# Then (in a separate terminal, keeps the tunnel open):
#   aws ssm start-session --target <InstanceId> \
#     --document-name AWS-StartPortForwardingSession \
#     --parameters '{"portNumber":["8000"],"localPortNumber":["8000"]}'
# And run the spike locally:
#   cd curriculum && uv run python -m plumb_curriculum.cli propose \
#     --backend http --base-url http://localhost:8000/v1 --model ornith-9b --n 10
#
# Notes:
# - Ornith-1.5-9B is `qwen3_5` architecture; if vLLM doesn't support it yet,
#   set ENGINE=ollama to fall back to llama.cpp (GGUF) which is broadly
#   supported (ENGINE=ollama MODEL=ornith-ai/Ornith-1.5-9B-GGUF).
# - Mirrors specula/cloud/aws_grpo.sh conventions (SSM, no SSH key, S3).
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
REGION=${AWS_REGION:-us-east-1}
export AWS_DEFAULT_REGION=$REGION
NAME=${AWS_NAME:-plumb-serve-$(date +%m%d-%H%M)}
ITYPE=${AWS_INSTANCE:-g6.xlarge}                # 1x L4 24GB
MODEL=${MODEL:-ornith-ai/Ornith-1.5-9B}
SERVED=${SERVED:-ornith-9b}
ENGINE=${ENGINE:-vllm}                          # vllm | ollama
ROLE_NAME=plumb-serve-ec2
SG_NAME=plumb-serve-ssm
AMI_NAME_GLOB='Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.*Ubuntu 22.04*'
DRY=${DRY:-0}

if [ "$DRY" = "1" ]; then
  echo "DRY RUN: would launch $ITYPE ($ENGINE serving $MODEL as '$SERVED') in $REGION"
  exit 0
fi

quota=$(aws service-quotas get-service-quota --service-code ec2 --quota-code L-DB2E81BA \
  --query Quota.Value --output text 2>/dev/null || echo 0)
if [ "${quota%.*}" -lt 8 ]; then
  echo "G/VT On-Demand quota is ${quota} vCPU in ${REGION} (need 8 for ${ITYPE})." >&2
  exit 2
fi

if ! aws iam get-role --role-name "$ROLE_NAME" >/dev/null 2>&1; then
  aws iam create-role --role-name "$ROLE_NAME" --assume-role-policy-document '{
    "Version":"2012-10-17",
    "Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]
  }' >/dev/null
  aws iam attach-role-policy --role-name "$ROLE_NAME" \
    --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
fi
PROFILE_ARN=$(aws iam get-instance-profile --instance-profile-name "$ROLE_NAME" \
  --query 'InstanceProfile.Arn' --output text 2>/dev/null || true)
if [ -z "$PROFILE_ARN" ]; then
  aws iam create-instance-profile --instance-profile-name "$ROLE_NAME" >/dev/null
  for _ in $(seq 1 20); do
    aws iam add-role-to-instance-profile --instance-profile-name "$ROLE_NAME" \
      --role-name "$ROLE_NAME" && break || sleep 2
  done
  PROFILE_ARN=$(aws iam get-instance-profile --instance-profile-name "$ROLE_NAME" \
    --query 'InstanceProfile.Arn' --output text)
fi

SG_ID=$(aws ec2 describe-security-groups --filters "Name=group-name,Values=$SG_NAME" \
  --query 'SecurityGroups[0].GroupId' --output text 2>/dev/null || true)
if [ -z "$SG_ID" ] || [ "$SG_ID" = "None" ]; then
  SG_ID=$(aws ec2 create-security-group --group-name "$SG_NAME" \
    --description "plumb-serve: SSM-only (no public ports)" --query 'GroupId' --output text)
fi

if [ "$ENGINE" = "vllm" ]; then
  SERVECMD="pip install -q vllm && vllm serve $MODEL --served-model-name $SERVED --port 8000 --max-model-len 16384 --host 0.0.0.0"
else
  # ollama + GGUF: most robust for the new qwen3_5 arch. Pulls from HF registry.
  SERVECMD="curl -fsSL https://ollama.com/install.sh | sh && ollama serve > /var/log/ollama-serve.log 2>&1 & sleep 8 && ollama pull $MODEL"
  echo "# NOTE: ollama shim = http://localhost:11434/v1, model id = '$MODEL'"
fi

USERDATA=$(cat <<EOF
#!/bin/bash
set -euxo pipefail
export PATH=/opt/conda/bin:\$PATH
source /opt/conda/etc/profile.d/conda.sh
conda activate pytorch
nvidia-smi -L
$SERVECMD > /var/log/plumb-serve.log 2>&1 &
echo "serve pid: \$!"
EOF
)

AMI=$(aws ec2 describe-images --owners amazon \
  --filters "Name=name,Values=$AMI_NAME_GLOB" \
  --query 'reverse(sort_by(Images[].{Name:Name,Id:ImageId,Date:CreationDate}, &Date))[0].Id' \
  --output text)

INSTANCE_ID=$(aws ec2 run-instances \
  --image-id "$AMI" --instance-type "$ITYPE" \
  --iam-instance-profile "Name=$ROLE_NAME" \
  --security-group-ids "$SG_ID" \
  --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":64,"VolumeType":"gp3"}}]' \
  --tag-specifications '[{"ResourceType":"instance","Tags":[
     {"Key":"Name","Value":"'"$NAME"'"},
     {"Key":"project","Value":"plumb"},
     {"Key":"role","Value":"serve"}]}]' \
  --user-data "$USERDATA" \
  --query 'Instances[0].InstanceId' --output text)

echo "launched $INSTANCE_ID ($ITYPE, $ENGINE, $MODEL)"
echo "waiting for SSM online..."
for _ in $(seq 1 60); do
  state=$(aws ssm describe-instance-information --filters "Key=InstanceIds,Values=$INSTANCE_ID" \
    --query 'InstanceInformationList[0].PingStatus' --output text 2>/dev/null || true)
  [ "$state" = "Online" ] && break
  sleep 10
done
echo "SSM: $state  (instance $INSTANCE_ID)"
echo "tunnel:  aws ssm start-session --target $INSTANCE_ID --document-name AWS-StartPortForwardingSession --parameters '{\"portNumber\":[\"8000\"],\"localPortNumber\":[\"8000\"]}'"
echo "spike:   cd curriculum && uv run python -m plumb_curriculum.cli propose --backend http --base-url http://localhost:8000/v1 --model $SERVED --n 10"
