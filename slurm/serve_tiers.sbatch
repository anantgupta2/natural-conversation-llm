#!/bin/bash
#SBATCH --job-name=convai_tiers
#SBATCH --account=gts-schava6-ideas_l40s
#SBATCH --qos=inferno
#SBATCH --partition=gpu-l40s
#SBATCH --gres=gpu:l40s:3
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH --time=4:00:00
#SBATCH --output=/storage/scratch1/1/agupta886/conv_ai/slurm/logs/%x-%j.out
# Serves both response tiers and runs $RUN against them, then exits:
#   GPUs 0,1: Tier 2 Qwen3.8-27B (TP=2, port 8011)   GPU 2: Tier 1 Qwen3-1.7B (port 8012, 45% of the GPU)
#   GPU 2 also hosts the client side (Laya controller, and later ASR/TTS).
# Env for the client: CONVAI_T1_URL / CONVAI_T2_URL. Example:
#   sbatch --export=ALL,RUN='.venv/bin/python bench/run_synthetic.py --controller silence --split dev' slurm/serve_tiers.sbatch
# T1_EXTRA: extra vllm flags for Tier 1, e.g. a LoRA decision adapter for rebut_qwen:
#   T1_EXTRA='--enable-lora --max-lora-rank 16 --lora-modules dec=/abs/path/to/adapter'
set -euo pipefail
ROOT=/storage/scratch1/1/agupta886/conv_ai
export HF_HOME=/storage/scratch1/1/agupta886/.cache/huggingface PYTHONUNBUFFERED=1
LOG=$ROOT/slurm/logs
nvidia-smi --query-gpu=index,name,memory.total --format=csv
source /storage/home/hcoda1/1/agupta886/r-nisha3-0/llm-env/bin/activate
CUDA_VISIBLE_DEVICES=0,1 vllm serve Qwen/Qwen3.8-27B --served-model-name qwen3.8-27b --port 8011 \
  --tensor-parallel-size 2 --max-model-len 16384 --gpu-memory-utilization 0.85 --language-model-only \
  --reasoning-parser qwen3 --enable-prefix-caching > $LOG/t2-$SLURM_JOB_ID.log 2>&1 &
T2=$!
CUDA_VISIBLE_DEVICES=2 vllm serve Qwen/Qwen3-1.7B --served-model-name qwen3-1.7b --port 8012 \
  --max-model-len 8192 --gpu-memory-utilization 0.45 --reasoning-parser qwen3 --enable-prefix-caching ${T1_EXTRA:-} \
  > $LOG/t1-$SLURM_JOB_ID.log 2>&1 &
T1=$!
deactivate
trap 'kill $T1 $T2 2>/dev/null || true' EXIT
for p in 8011 8012; do
  until curl -sf http://localhost:$p/v1/models >/dev/null; do
    kill -0 $T1 2>/dev/null && kill -0 $T2 2>/dev/null || { echo "a server died"; tail -30 $LOG/t1-$SLURM_JOB_ID.log $LOG/t2-$SLURM_JOB_ID.log; exit 1; }
    sleep 10
  done
done
echo "SERVERS_UP $(date)"
export CONVAI_T1_URL=http://localhost:8012/v1 CONVAI_T2_URL=http://localhost:8011/v1 CUDA_VISIBLE_DEVICES=2
cd $ROOT
bash -c "$RUN"
echo "RUN_DONE $(date)"
