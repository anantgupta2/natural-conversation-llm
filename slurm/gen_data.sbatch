#!/bin/bash
#SBATCH --job-name=convai_gen
#SBATCH --account=gts-schava6-ideas_l40s
#SBATCH --qos=inferno
#SBATCH --partition=gpu-l40s
#SBATCH --gres=gpu:l40s:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=6:00:00
#SBATCH --output=/storage/scratch1/1/agupta886/conv_ai/slurm/logs/%x-%j.out
# Phase 1 data generation: serve Qwen3.8-27B (bf16, TP=2 on 2x L40S) with vLLM, run data/gen_dataset.py against it,
# then exit so the GPUs are released. Resumable: rerunning skips finished generation jobs.
# Env: GEN_ARGS (extra args for gen_dataset.py, e.g. "--limit 4" for a smoke).
set -euo pipefail
ROOT=/storage/scratch1/1/agupta886/conv_ai
PORT=${PORT:-8011}
export HF_HOME=/storage/scratch1/1/agupta886/.cache/huggingface PYTHONUNBUFFERED=1
source /storage/home/hcoda1/1/agupta886/r-nisha3-0/llm-env/bin/activate
nvidia-smi --query-gpu=name,memory.total --format=csv
vllm serve Qwen/Qwen3.8-27B --served-model-name qwen3.8-27b --port $PORT \
  --tensor-parallel-size 2 --max-model-len 16384 --gpu-memory-utilization 0.85 --language-model-only \
  --reasoning-parser qwen3 --enable-prefix-caching > $ROOT/slurm/logs/vllm-$SLURM_JOB_ID.log 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
until curl -sf http://localhost:$PORT/v1/models >/dev/null; do
  kill -0 $SERVER 2>/dev/null || { echo "server died"; tail -50 $ROOT/slurm/logs/vllm-$SLURM_JOB_ID.log; exit 1; }
  sleep 10
done
echo "SERVER_UP $(date)"
# the client uses the project venv (openai client); vLLM stays in llm-env
# pilot: first 8 jobs (mixed kinds); abort if fewer than half of the generated items pass validation
$ROOT/.venv/bin/python $ROOT/data/gen_dataset.py --endpoint http://localhost:$PORT/v1 --limit 8 --stats-file $ROOT/data/raw/_pilot_stats.json
$ROOT/.venv/bin/python - <<PY
import json,sys; s=json.load(open("$ROOT/data/raw/_pilot_stats.json"))
k=sum(v for x,v in s.items() if x.endswith("_kept")); r=sum(v for x,v in s.items() if x.endswith("_rejected"))
print("PILOT kept", k, "rejected", r); sys.exit(0 if k > 0 and k >= r else 3)
PY
$ROOT/.venv/bin/python $ROOT/data/gen_dataset.py --endpoint http://localhost:$PORT/v1 ${GEN_ARGS:-}
echo "GEN_DONE $(date)"
wc -l $ROOT/data/raw/*.jsonl
