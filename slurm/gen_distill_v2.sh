#!/bin/bash
# 11-17 data enrichment, run inside slurm/serve_tiers.sbatch (RUN="bash slurm/gen_distill_v2.sh").
# A script file because sbatch --export splits on commas (the --counts list was cut off on the first try).
set -euo pipefail
D=data/distill
.venv-speech/bin/python data/gen_distill.py --counts math_err_mix=1200,math_ok=750,fact_err=450,fact_ok=300 \
  --rebut-only --new-rows --concurrency 48
cat $D/train_all_v1.jsonl $D/train_new.jsonl > $D/train_all_v2.jsonl
cat $D/dev_all_v1.jsonl $D/dev_new.jsonl > $D/dev_all_v2.jsonl
wc -l $D/*_v1.jsonl $D/*_new.jsonl $D/*_v2.jsonl
