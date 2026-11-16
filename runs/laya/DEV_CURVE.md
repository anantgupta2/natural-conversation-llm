# Trained Laya: dev agreement with rebut_v10's LLM decisions (balanced accuracy; 0.5 = chance)

Dev = data/distill/dev_all_v1.jsonl (held-out generated items + AMI dev meetings); same rows for every column.
| decision | zero-shot | 1 ep (distill_e2_ep1) | 2 ep (distill_e2) | ep3 of 4 (distill_v1_ep3) | ep4 of 4 (distill_v1) |
|---|---|---|---|---|---|
| addressed (stop when talked over?) | 0.51 | 0.94 | 0.94 | 0.94 | 0.95 |
| done, short pause | 0.49 | 0.83 | 0.83 | 0.84 | 0.84 |
| done, long pause | 0.51 | 0.74 | 0.78 | 0.78 | 0.78 |
| rebut (cut in now?) | 0.51 | 0.70 | 0.76 | 0.75 | 0.75 |
| done vs AMI humans, short / long | 0.52 / 0.52 | 0.70 / 0.64 | 0.68 / 0.66 | 0.66 / 0.65 | 0.66 / 0.65 |
Decision time ~18 ms on one L40S for every checkpoint. Sources: slurm/logs/convai_laya_eval_*.out, runs/laya/*/eval_dev.json.
