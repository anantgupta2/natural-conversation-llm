# Runs

| date | job id | account | what | status |
|---|---|---|---|---|
| 2026-11-14 | (in-session, CPU) | none | zero-shot Laya smoke | done: see PLAN.md Phase 0 outcome |
| 2026-11-14 | 15625723 | gts-schava6-ideas_l40s / inferno | Phase 1 data gen: Qwen3.8-27B TP=2 + gen_dataset.py (pilot guard) | done: 591 amb, 153 endturn, 90 bargein, 208 simple |
| 2026-11-14 | 15626101 | gts-schava6-ideas_l40s / inferno | Phase 1 LLM consistency filter (verify_llm.py), afterok 15625723 | CANCELLED by Claude 11-14 after re-scope (clarification now minor; verdicts saved, resumable) |
| 2026-11-14 | 15627522 | gts-schava6-ideas_l40s / inferno | Pipeline test: Qwen3.8-27B + Qwen3-1.7B served; run_synthetic dev with silence, laya0, oracle | pending |
| 2026-11-14 | 15628182 | gts-schava6-ideas_l40s / inferno | Audio benchmarks (FDB v1+v1.5 all tasks, MIB) agent outputs, controller=silence | pending |
| 2026-11-14 | 15628183 | gts-schava6-ideas_l40s / inferno | Audio benchmarks (FDB v1+v1.5 all tasks, MIB) agent outputs, controller=laya0 | pending |
| 2026-11-14 | 15629253 | gts-schava6-ideas_l40s / inferno | Score silence benchmark outputs (FDB+MIB own scripts, Mistral judge), afterany 15628182 | pending |
| 2026-11-14 | 15629254 | gts-schava6-ideas_l40s / inferno | Score laya0 benchmark outputs (FDB+MIB own scripts, Mistral judge), afterany 15628183 | pending |
