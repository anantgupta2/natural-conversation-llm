#!/bin/bash
# 11-17: locate the mistake sentence of every error item with the 27B, then drop teacher labels that contradict
# ground truth (data/filter_teacher.py). Run inside slurm/serve_tiers.sbatch: RUN="bash slurm/filter_teacher.sh".
set -euo pipefail
.venv-speech/bin/python data/filter_teacher.py --concurrency 48
wc -l data/distill/*_v2f.jsonl
