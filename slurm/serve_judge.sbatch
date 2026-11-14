#!/bin/bash
#SBATCH --job-name=convai_judge
#SBATCH --account=gts-schava6-ideas_l40s
#SBATCH --qos=inferno
#SBATCH --partition=gpu-l40s
#SBATCH --gres=gpu:l40s:3
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=4:00:00
#SBATCH --output=/storage/scratch1/1/agupta886/conv_ai/slurm/logs/%x-%j.out
# Judge for benchmark scoring: Mistral-Small-3.2-24B (Apache-2.0) on GPUs 0,1, served under the names the
# benchmark scripts call (gpt-4o-2024-08-06, gpt-4-turbo) and "judge" (MIB --model). GPU 2 runs Parakeet ASR.
# Then runs $RUN (e.g. 'bash bench/score.sh silence').
set -euo pipefail
ROOT=/storage/scratch1/1/agupta886/conv_ai
export HF_HOME=/storage/scratch1/1/agupta886/.cache/huggingface PYTHONUNBUFFERED=1
source /storage/home/hcoda1/1/agupta886/r-nisha3-0/llm-env/bin/activate
CUDA_VISIBLE_DEVICES=0,1 vllm serve mistralai/Mistral-Small-3.2-24B-Instruct-2506 \
  --served-model-name judge gpt-4o-2024-08-06 gpt-4-turbo --port 8013 \
  --tokenizer-mode mistral --config-format mistral --load-format mistral --limit-mm-per-prompt '{"image":0}' \
  --tensor-parallel-size 2 --max-model-len 16384 --gpu-memory-utilization 0.85 > $ROOT/slurm/logs/judge-$SLURM_JOB_ID.log 2>&1 &
J=$!
deactivate
trap 'kill $J 2>/dev/null || true' EXIT
until curl -sf http://localhost:8013/v1/models >/dev/null; do
  kill -0 $J 2>/dev/null || { echo "judge died"; tail -40 $ROOT/slurm/logs/judge-$SLURM_JOB_ID.log; exit 1; }
  sleep 10
done
echo "JUDGE_UP $(date)"
export OPENAI_BASE_URL=http://localhost:8013/v1 OPENAI_API_KEY=EMPTY CUDA_VISIBLE_DEVICES=2
cd $ROOT
bash -c "$RUN"
echo "RUN_DONE $(date)"
