#!/usr/bin/env bash
# GCP $300 fallback: spot L4 training marathon under strict budget.
# Prereq: gcloud active account you@example.com, project
# your-gcp-project, Compute API enabled (done 2026-08-17).
#
# NOTE: this script clones the repo from a git remote — the plumb repo has NO
# remote configured yet, so push it first:
#   git remote add origin <your-repo-url> && git push -u origin main
# Then either export REPO_URL or the script fails fast below.
#
# NOTE ON PREEMPTION: spot instances can be reclaimed at any time and there is
# no resume on a fresh VM. Treat this as a marathon launcher, not a durable
# trainer — the Modal Volume is the resumable path. Pass --no-preemptible to
# the script to get a (non-reclaimable) on-demand instance instead.
set -euo pipefail

PROJECT=${GCP_PROJECT:-your-gcp-project}
ZONE=${GCP_ZONE:-us-central1-a}
MACHINE=${GCP_MACHINE:-g2-standard-12}   # 1x L4
REPO_URL=${REPO_URL:-https://github.com/caiotheodoro/plumb.git}
DATA_PATH=${DATA_PATH:-forge/data/train.jsonl}
NAME="plumb-train-$(date +%m%d-%H%M)"
PREEMPTIBLE=--preemptible
if [ "${1:-}" = "--no-preemptible" ]; then
  PREEMPTIBLE=""
  echo ">> running ON-DEMAND (non-preemptible)"
fi

echo ">> verifying repo is reachable: $REPO_URL"
if ! git ls-remote --exit-code "$REPO_URL" >/dev/null 2>&1; then
  echo "!! cannot reach $REPO_URL" >&2
  echo "   the plumb repo has no git remote yet — push it first, then set REPO_URL." >&2
  echo "   e.g.  git remote add origin <your-repo-url> && git push -u origin main" >&2
  exit 1
fi

# HF_TOKEN: read from env (export before running) or store it in GCP metadata:
#   gcloud compute instances add-metadata "$NAME" --zone="$ZONE" \
#     --metadata=Hf_Token=...
# The startup script below fetches it from the instance metadata.
if [ -z "${HF_TOKEN:-}" ]; then
  echo "!! HF_TOKEN is unset; gated models (Qwen3.8-27B) may fail to load." >&2
fi

STARTUP_SCRIPT=$(cat <<EOF
#!/bin/bash
set -euxo pipefail
export HF_TOKEN=\$(curl -s -H "Metadata-Flavor: Google" \\
  http://metadata.google.internal/computeMetadata/v1/instance/attributes/Hf_Token)
apt-get update && apt-get install -y python3-pip python3-venv git
pip3 install --no-cache-dir \\
  torch transformers peft trl accelerate datasets bitsandbytes pydantic click
cd /root && git clone "$REPO_URL" plumb && cd plumb
pip3 install --no-deps -e /root/plumb/model -e /root/plumb/forge
cd /root/plumb && python3 -m plumb_model.train \\
  --data "$DATA_PATH" 2>&1 | tee /root/train.log
EOF
)

gcloud compute instances create "$NAME" \
  --project="$PROJECT" --zone="$ZONE" --machine-type="$MACHINE" \
  --accelerator=type=nvidia-l4,count=1 \
  --maintenance-policy=TERMINATE $PREEMPTIBLE \
  --image-family=ubuntu-2204-lts --image-project=ubuntu-os-cloud \
  --boot-disk-size=100GB \
  --metadata=Hf_Token="${HF_TOKEN:-}" \
  --metadata=startup-script="$STARTUP_SCRIPT"

echo "started $NAME (spot L4) — gcloud compute ssh $NAME --zone=$ZONE"
echo "tail the run:  gcloud compute ssh $NAME --zone=$ZONE -- 'tail -f /root/train.log'"
