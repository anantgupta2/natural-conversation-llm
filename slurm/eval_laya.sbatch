#!/bin/bash
#SBATCH --job-name=convai_laya_eval
#SBATCH --account=gts-schava6-ideas_l40s
#SBATCH --qos=inferno
#SBATCH --partition=gpu-l40s
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=2:00:00
#SBATCH --output=/storage/scratch1/1/agupta886/conv_ai/slurm/logs/%x-%j.out
# Dev agreement + thresholds.json for one trained Laya checkpoint. Env: CKPT (dir under runs/laya).
set -euo pipefail
ROOT=/storage/scratch1/1/agupta886/conv_ai
export HF_HOME=/storage/scratch1/1/agupta886/.cache/huggingface PYTHONUNBUFFERED=1
cd $ROOT
# FROM (optional): copy runs/laya/$FROM (e.g. distill_v2/checkpoint_ep1) to runs/laya/$CKPT first
if [ -n "${FROM:-}" ]; then rm -rf runs/laya/$CKPT; cp -r runs/laya/$FROM runs/laya/$CKPT; fi
$ROOT/.venv/bin/python controller/eval_distill.py runs/laya/$CKPT --dev ${DEV:-data/distill/dev_all.jsonl} ${OUT:+--out $OUT}
