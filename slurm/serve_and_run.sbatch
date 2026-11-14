#!/bin/bash
#SBATCH --job-name=convai_serve
#SBATCH --account=gts-schava6-ideas_l40s
#SBATCH --qos=inferno
#SBATCH --partition=gpu-l40s
#SBATCH --gres=gpu:l40s:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=4:00:00
#SBATCH --output=/storage/scratch1/1/agupta886/conv_ai/slurm/logs/%x-%j.out
# Generic: serve Qwen3.8-27B (bf16, TP=2 on 2x L40S) with vLLM, run the shell command in $RUN against $ENDPOINT,
# then exit so the GPUs are released. Example: sbatch --export=ALL,RUN='.venv/bin/python data/verify_llm.py --endpoint $ENDPOINT' ...
set -euo pipefail
ROOT=/storage/scratch1/1/agupta886/conv_ai
PORT=${PORT:-8011}
export HF_HOME=/storage/scratch1/1/agupta886/.cache/huggingface PYTHONUNBUFFERED=1
source /storage/home/hcoda1/1/agupta886/r-nisha3-0/llm-env/bin/activate
nvidia-smi --query-gpu=name,memory.total --format=csv
vllm serve Qwen/Qwen3.8-27B --served-model-name qwen3.8-27b --port $PORT \
  --tensor-parallel-size 2 --max-model-len ${MAXLEN:-16384} --gpu-memory-utilization 0.85 --language-model-only \
  --reasoning-parser qwen3 --enable-prefix-caching > $ROOT/slurm/logs/vllm-$SLURM_JOB_ID.log 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
until curl -sf http://localhost:$PORT/v1/models >/dev/null; do
  kill -0 $SERVER 2>/dev/null || { echo "server died"; tail -50 $ROOT/slurm/logs/vllm-$SLURM_JOB_ID.log; exit 1; }
  sleep 10
done
echo "SERVER_UP $(date)"
# run the client command(s) given in RUN (endpoint in $ENDPOINT), then exit and release the GPUs
export ENDPOINT=http://localhost:$PORT/v1
cd $ROOT
bash -c "$RUN"
echo "RUN_DONE $(date)"
