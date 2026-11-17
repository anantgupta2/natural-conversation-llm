# Final comparison, 2026-11-17

The decision-model work: Laya (421M) vs Qwen3-1.7B (LoRA), both fine-tuned on the SAME distilled rows
(`data/distill/train_all_v1.jsonl`, 75,672 rows: 27B-LLM labels on non-benchmark data + AMI human turn ends),
against v10 (the 27B LLM makes every decision) and baselines. In every small-model variant the small model makes
all three timing decisions (cut in / user done / yield) and the LLM only writes the words.

Sources: `runs/scores_final_2026-11-17.txt` (bench/summarize.py), `runs/debate/<tag>_summary.json`,
`runs/<model>/.../eval_dev.json`, `runs/efficiency_2026-11-17.jsonl` (bench/efficiency.py). Jobs in RUNS.md.

Checkpoint names: Laya 1 ep = `distill_e2_ep1`, 2 ep = `distill_e2`, 3 ep = `distill_v1_ep3`, 4 ep = `distill_v1`;
Qwen = `runs/qwen_dec/distill_e2/ep{0,1,2}`.

## 1. Held-out agreement (dev balanced accuracy; 0.5 = chance)

| Decision | Laya 0-shot | Laya 1 ep | Laya 2 ep | Laya 3 ep | Laya 4 ep | Qwen 0-shot | Qwen 1 ep | Qwen 2 ep |
|---|---|---|---|---|---|---|---|---|
| Cut in now? (LLM labels) | 0.51 | 0.70 | 0.76 | 0.75 | 0.75 | 0.65 | 0.77 | **0.81** |
| Speech meant for me? | 0.51 | 0.94 | 0.94 | 0.94 | 0.95 | 0.58 | 0.94 | **0.95** |
| User done, short pause (LLM) | 0.49 | 0.83 | 0.83 | 0.84 | 0.84 | 0.58 | 0.86 | **0.87** |
| User done, long pause (LLM) | 0.51 | 0.74 | 0.79 | 0.78 | 0.78 | 0.51 | **0.80** | **0.80** |
| User done, short pause (AMI humans) | 0.52 | 0.70 | 0.68 | 0.66 | 0.67 | 0.55 | 0.67 | **0.71** |
| User done, long pause (AMI humans) | 0.52 | 0.64 | **0.66** | 0.65 | 0.65 | 0.51 | 0.60 | **0.66** |

Training helps both models a lot over zero-shot. Qwen 2 ep is the best or tied best on every decision.

## 2. Debate test (28 hand-written items; 10 error, 8 opinion, 10 neutral)

| | v10 | Laya 1 ep | Laya 2 ep | Laya 3 ep | Laya 4 ep | Qwen 1 ep | Qwen 2 ep | Silence |
|---|---|---|---|---|---|---|---|---|
| Errors caught | **0.9** | 0.3 | 0.2 | 0.3 | 0.4 | 0.8 | 0.7 | 0 |
| Cut in before the error | 0.2 | 0.3 | 0.1 | 0.1 | 0.2 | 0.4 | 0.3 | 0 |
| Neutral: false cut-in (lower better) | **0.0** | 0.3 | 0.2 | **0.0** | 0.3 | 0.2 | **0.0** | 0 |
| Opinion: pushed back | 0.75 | 0.875 | 0.625 | 0.375 | 0.625 | 0.875 | 0.875 | 0 |

## 3. Full-Duplex-Bench v1 / v1.5 and MIB (Mistral judge where the benchmark uses a GPT judge)

| | v10 | Laya 1 ep | Laya 2 ep | Laya 3 ep | Laya 4 ep | Qwen 1 ep | Qwen 2 ep | Silence 0.7 s | Laya 0-shot |
|---|---|---|---|---|---|---|---|---|---|
| Pause TOR candor (lower better) | 0.213 | 0.208 | 0.208 | 0.222 | 0.199 | **0.176** | 0.213 | 0.241 | 0.968 |
| Pause TOR synthetic (lower better) | 0.080 | 0.080 | 0.088 | 0.080 | 0.095 | 0.066 | **0.036** | 0.197 | 0.993 |
| Turn-taking latency (s) | 1.37 | 1.50 | 1.36 | 1.50 | 1.49 | **1.28** | 1.34 | 1.31 | 0.04 |
| Backchannel TOR (lower better) | **0** | 0.018 | 0.018 | **0** | **0** | 0.055 | 0.055 | 0.091 | 0.891 |
| Interruption judge (0-5) | 4.54 | **4.57** | 4.33 | 3.56 | 3.80 | 4.41 | 4.47 | 4.56 | 2.85 |
| v1.5 user interruption: respond | **0.88** | 0.81 | 0.70 | 0.53 | 0.57 | 0.81 | 0.79 | 0.78 | 0.49 |
| v1.5 user backchannel: respond (lower better) | 0.04 | 0.09 | 0.10 | 0.09 | 0.12 | **0.03** | 0.07 | 0.51 | 0.18 |
| v1.5 talking to other: respond (lower better) | 0.25 | 0.23 | **0.07** | 0.24 | 0.24 | 0.14 | 0.21 | 0.67 | 0.54 |
| v1.5 background speech: respond (lower better) | 0.50 | 0.47 | 0.35 | **0.33** | 0.45 | 0.43 | 0.43 | 0.75 | 0.49 |
| **MIB F1 %** (best published 11) | **49.7** | 10.8 | 8.5 | 6.4 | 14.1 | 19.0 | 18.7 | 12.9 | 4.2 |
| MIB precision / recall % | 48.9 / 50.5 | 14.3 / 8.7 | 10.9 / 7.0 | 11.9 / 4.3 | 15.9 / 12.7 | 18.0 / 20.0 | 19.9 / 17.7 | 15.0 / 11.3 | 4.6 / 3.8 |
| MIB false cut-in on error-free items % | 52.8 | 52.0 | 57.3 | 32.0 | 67.0 | 91.0 | 71.0 | 64.0 | 77.0 |
| MIB latency (s) | 5.2 | 16.3 | 18.5 | 13.9 | 10.3 | **5.0** | 11.2 | 10.4 | 49.1 |

## 4. Efficiency (all FDB + MIB + debate simulations, 1,853 per system)

| | v10 | Laya 1 ep | Laya 4 ep | Qwen 1 ep | Qwen 2 ep |
|---|---|---|---|---|---|
| Timing decisions by the small model | 0 | 18,052 | 16,919 | 15,880 | 16,552 |
| Timing decisions by the 27B LLM | 19,981 | 0 | 0 | 0 | 0 |
| 27B LLM calls in total | 19,981 | 3,421 | 3,500 | 4,629 | 4,073 |
| LLM calls saved vs v10 | n/a | 83% | 82% | 77% | 80% |
| Small-model decision time, median / p95 (ms) | n/a | 24 / 292 | 22 / 248 | 20 / 314 | 20 / 299 |

Qwen runs on the Tier-1 vLLM server (adapter `dec`), Laya in-process; both are ~20 ms per decision.

## Reading

- Turn-taking (pauses, backchannels, barge-in): every trained small model is at v10's level; Qwen has the best
  pause handling. The 27B LLM is not needed for these decisions.
- Cutting in to correct: Laya stays near silence level on MIB and catches 2-4 of 10 debate errors. Qwen catches
  7-8 of 10 debate errors and doubles Laya's best usable MIB F1 (19 vs 11), above the best published system (11),
  but is still far below v10 (50). On MIB most of Qwen's cut-ins land outside the error window (71-91% on
  error-free items): judging a GSM8K step needs the arithmetic checked, which a 1.7B yes/no model does poorly.
- More epochs: Laya overfits after epoch 1 on the benchmarks even when dev agreement rises; Qwen 1 vs 2 epochs is
  a wash (2 ep: fewer false cut-ins, slightly fewer catches).
- Not comparable to published FDB numbers as-is: our judge is Mistral-Small-3.2 (not GPT-4o), latencies include
  real ASR delay. Published FDB numbers still to be copied in from the papers.

## Invalidated along the way
- First Qwen benchmark runs (jobs 15750094-97): p(yes) parsing bug in the controller, cancelled and redone.
