#!/bin/bash
#SBATCH --job-name=convai_qwen_dec
#SBATCH --account=gts-schava6-ideas_l40s
#SBATCH --qos=inferno
#SBATCH --partition=gpu-l40s
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=8:00:00
#SBATCH --output=/storage/scratch1/1/agupta886/conv_ai/slurm/logs/%x-%j.out
# Qwen3-1.7B LoRA timing-decision model on the distill rows (controller/train_qwen_dec.py). Env: NAME, EPOCHS.
set -euo pipefail
ROOT=/storage/scratch1/1/agupta886/conv_ai
export HF_HOME=/storage/scratch1/1/agupta886/.cache/huggingface PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
cd $ROOT
nvidia-smi --query-gpu=name,memory.total --format=csv
/storage/home/hcoda1/1/agupta886/r-nisha3-0/llm-env/bin/python controller/train_qwen_dec.py \
  --out runs/qwen_dec/${NAME:-distill_e2} --epochs ${EPOCHS:-2} \
  --train ${TRAIN:-data/distill/train_all_v1.jsonl} --dev ${DEV:-data/distill/dev_all_v1.jsonl} ${EVAL_ONLY:+--eval-only $EVAL_ONLY}
