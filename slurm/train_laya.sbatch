#!/bin/bash
#SBATCH --job-name=convai_laya
#SBATCH --account=gts-schava6-ideas_l40s
#SBATCH --qos=inferno
#SBATCH --partition=gpu-l40s
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=8:00:00
#SBATCH --output=/storage/scratch1/1/agupta886/conv_ai/slurm/logs/%x-%j.out
# Phase 2: fine-tune Laya on the controller rows. Env: NAME (run dir under runs/laya), LR, LOSS, SEED, EPOCHS.
set -euo pipefail
ROOT=/storage/scratch1/1/agupta886/conv_ai
export HF_HOME=/storage/scratch1/1/agupta886/.cache/huggingface PYTHONUNBUFFERED=1
cd $ROOT
nvidia-smi --query-gpu=name,memory.total --format=csv
NAME=${NAME:-lr${LR:-2.5e-5}_${LOSS:-rlcd}_s${SEED:-0}}
$ROOT/.venv/bin/python controller/train_laya.py --train data/splits/train.jsonl --dev data/splits/dev.jsonl \
  --out runs/laya/$NAME --lr ${LR:-2.5e-5} --loss ${LOSS:-rlcd} --seed ${SEED:-0} --epochs ${EPOCHS:-4}
