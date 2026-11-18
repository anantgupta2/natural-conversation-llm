# Final comparison, data v2f (enriched + filtered teacher labels), 2026-11-18

Copied from README.md section 5.2; raw scores in runs/scores_final_v2f_2026-11-17.txt, efficiency in runs/efficiency_v2f_2026-11-17.jsonl, jobs in RUNS.md.


Same recipes, trained on `train_all_v2f.jsonl`. Every epoch is benchmarked. Sources:
`runs/FINAL_TABLE_v2f_2026-11-17.md`, `runs/scores_final_v2f_2026-11-17.txt`,
`runs/efficiency_v2f_2026-11-17.jsonl`.

**Held-out agreement, like for like.** All models are scored on the same filtered dev (`dev_all_v2f`), so the old
models are scored on the same cleaner labels. Balanced accuracy is taken at each model's tuned threshold, the one used
in the benchmarks; the AMI columns are at 0.5.

| Decision | Laya v1 1 ep | Laya v2f 1 ep | Laya v2f 2 ep | Qwen v1 1 ep | Qwen v1 2 ep | Qwen v2f 1 ep | Qwen v2f 2 ep |
|---|---|---|---|---|---|---|---|
| Cut in now? | 0.79 | 0.81 | 0.86 | 0.85 | 0.87 | **0.93** | **0.93** |
| Speech meant for me? | 0.96 | 0.96 | 0.96 | 0.96 | 0.96 | **0.97** | **0.97** |
| User done, short pause | 0.84 | 0.82 | 0.86 | 0.87 | **0.87** | 0.84 | 0.86 |
| User done, long pause | 0.78 | 0.80 | 0.79 | 0.80 | 0.81 | **0.83** | **0.83** |
| AMI short / long (humans) | 0.70 / 0.64 | 0.70 / 0.65 | 0.68 / 0.63 | 0.67 / 0.60 | **0.71 / 0.66** | 0.70 / 0.64 | 0.68 / 0.63 |

Caveat: the filtered dev contains the new error kinds the v1 models never saw (for example the mixed math errors),
so part of the cut-in gain is the training data matching the dev data. MIB below is the fully held-out test.
Several tuned Laya thresholds sit at the edge of the search range (cut-in 0.05; long pause 0.95): its p(yes) is
compressed. The range was kept at 0.05-0.95 for every checkpoint.

**Debate test:**

| | v10 | Laya v1 1 ep | Laya v2f 1 ep | Laya v2f 2 ep | Qwen v1 1 ep | Qwen v1 2 ep | Qwen v2f 1 ep | Qwen v2f 2 ep |
|---|---|---|---|---|---|---|---|---|
| Errors caught | **0.9** | 0.3 | 0.1 | 0.0 | 0.8 | 0.7 | 0.7 | 0.8 |
| Cut in before the error | 0.2 | 0.3 | 0.4 | 0.4 | 0.4 | 0.3 | 0.4 | 0.3 |
| Neutral: false cut-in | **0.0** | 0.3 | 0.1 | 0.2 | 0.2 | **0.0** | **0.0** | 0.1 |
| Opinion: pushed back | 0.75 | 0.875 | 0.75 | 0.875 | 0.875 | 0.875 | 0.875 | 0.75 |

**Full-Duplex-Bench and MIB:**

| | v10 | Laya v1 1 ep | Laya v2f 1 ep | Laya v2f 2 ep | Qwen v1 1 ep | Qwen v1 2 ep | Qwen v2f 1 ep | Qwen v2f 2 ep |
|---|---|---|---|---|---|---|---|---|
| Pause takeover candor / synthetic (lower better) | 0.213 / 0.080 | 0.208 / 0.080 | 0.199 / 0.095 | **0.167** / 0.095 | 0.176 / 0.066 | 0.213 / **0.036** | 0.185 / 0.044 | 0.194 / 0.051 |
| Backchannel takeover (lower better) | **0** | 0.018 | **0** | 0.036 | 0.055 | 0.055 | **0** | 0.018 |
| Interruption judge (0-5) | 4.54 | 4.57 | **4.57** | 4.52 | 4.41 | 4.47 | 4.36 | 4.32 |
| v1.5 user interruption: respond | **0.88** | 0.81 | 0.80 | 0.81 | 0.81 | 0.79 | 0.80 | 0.76 |
| v1.5 user backchannel: respond (lower better) | 0.04 | 0.09 | 0.08 | 0.07 | **0.03** | 0.07 | 0.04 | **0.03** |
| v1.5 talking to other: respond (lower better) | 0.25 | 0.23 | 0.16 | 0.18 | **0.14** | 0.21 | 0.18 | 0.18 |
| v1.5 background speech: respond (lower better) | 0.50 | 0.47 | 0.34 | 0.32 | 0.43 | 0.43 | **0.31** | 0.33 |
| **MIB F1 %** | **49.7** | 10.8 | 0.6 | 2.1 | 19.0 | 18.7 | 18.4 | 20.5 |
| MIB precision / recall % | **48.9 / 50.5** | 14.3 / 8.7 | 2.0 / 0.3 | 4.9 / 1.3 | 18.0 / 20.0 | 19.9 / 17.7 | 25.6 / 14.3 | 28.6 / 16.0 |
| MIB false cut-in on error-free items % (lower better) | 52.8 | 52.0 | **16.7** | 25.7 | 91.0 | 71.0 | 41.7 | 40.0 |
| MIB latency (s) | 5.2 | 16.3 | 24.7 | 32.4 | 5.0 | 11.2 | 17.1 | 15.6 |

**Efficiency** (1,853 simulations per system): 27B calls fall from 19,981 (v10) and 3,421-4,629 (v1 models) to
2,512-2,993 (v2f models), because they cut in less. Small-model decision time is 19-31 ms median and 236-249 ms p95.

**Reading:**
- **Teacher filtering removes the teacher's false alarms.** Qwen's false cut-ins on error-free MIB items fall from
  71-91% to 40-42%, below the teacher's own 53%. Precision rises from 18-20% to 26-29%.
- **It does not teach error detection.** Qwen's MIB recall drops slightly (17-20% to 14-16%), and its F1 stays at
  18-21%, best for Qwen v2f after 2 epochs (20.5). That is still above the best published system (11) and far below
  the 27B teacher (50). Most likely, judging a math step needs the arithmetic checked, which a 1.7B yes/no
  classifier cannot do; the large LLM can.
- **Laya cannot learn the cut-in decision.** With the false-alarm labels gone it almost never cuts in (MIB F1
  0.6-2.1; 0-1 of 10 debate errors). Its v1 MIB score came mostly from imitating the teacher's indiscriminate
  cut-ins.
- **Turn-taking and barge-in stay at v10's level for every model,** and the filtered models ignore talk aimed at
  someone else and background speech better (0.31-0.34 respond vs 0.43-0.50), because the filter dropped the
  teacher's wrong "yield" labels on exactly those cases.
- **Epochs:** on v2f, Qwen's 2nd epoch is slightly better on MIB and the debate test; Laya's 2nd epoch is still
  near zero on cut-ins.

---

