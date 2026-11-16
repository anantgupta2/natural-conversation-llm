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
# DISTILL=1 (11-16): rows of data/gen_distill.py + data/ami_turnend.py, then thresholds via controller/eval_distill.py
if [ "${DISTILL:-0}" = 1 ]; then
  $ROOT/.venv-speech/bin/python data/gen_distill.py --rows-only  # rebuild the rows with the overlap-row cap
  cat data/distill/train.jsonl data/ami_turnend/train.jsonl > data/distill/train_all.jsonl
  cat data/distill/dev.jsonl data/ami_turnend/dev.jsonl > data/distill/dev_all.jsonl
  TRAIN=data/distill/train_all.jsonl; DEV=data/distill/dev_all.jsonl
fi
$ROOT/.venv/bin/python controller/train_laya.py --train ${TRAIN:-data/splits/train.jsonl} --dev ${DEV:-data/splits/dev.jsonl} \
  --out runs/laya/$NAME --lr ${LR:-2.5e-5} --loss ${LOSS:-rlcd} --seed ${SEED:-0} --epochs ${EPOCHS:-4}
if [ "${DISTILL:-0}" = 1 ]; then $ROOT/.venv/bin/python controller/eval_distill.py runs/laya/$NAME --dev $DEV; fi
