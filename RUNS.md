# Runs

| date | job id | account | what | status |
|---|---|---|---|---|
| 2026-11-14 | (in-session, CPU) | none | zero-shot Laya smoke | done: see PLAN.md Phase 0 outcome |
| 2026-11-14 | 15625723 | gts-schava6-ideas_l40s / inferno | Phase 1 data gen: Qwen3.8-27B TP=2 + gen_dataset.py (pilot guard) | running; pilot 43 kept / 5 rejected |
| 2026-11-14 | 15626101 | gts-schava6-ideas_l40s / inferno | Phase 1 LLM consistency filter (verify_llm.py), afterok 15625723 | pending |
| 2026-11-14 | 15627522 | gts-schava6-ideas_l40s / inferno | Pipeline test: Qwen3.8-27B + Qwen3-1.7B served; run_synthetic dev with silence, laya0, oracle | pending |
