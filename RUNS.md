# Runs

| date | job id | account | what | status |
|---|---|---|---|---|
| 2026-11-14 | (in-session, CPU) | none | zero-shot Laya smoke | done: see PLAN.md Phase 0 outcome |
| 2026-11-14 | 15625723 | gts-schava6-ideas_l40s / inferno | Phase 1 data gen: Qwen3.8-27B TP=2 + gen_dataset.py (pilot guard) | done: 591 amb, 153 endturn, 90 bargein, 208 simple |
| 2026-11-14 | 15626101 | gts-schava6-ideas_l40s / inferno | Phase 1 LLM consistency filter (verify_llm.py), afterok 15625723 | CANCELLED by Claude 11-14 after re-scope (clarification now minor; verdicts saved, resumable) |
| 2026-11-14 | 15627522 | gts-schava6-ideas_l40s / inferno | Pipeline test: Qwen3.8-27B + Qwen3-1.7B served; run_synthetic dev with silence, laya0, oracle | done: runs/synthetic/*summary |
| 2026-11-14 | 15628182 | gts-schava6-ideas_l40s / inferno | Audio benchmarks (FDB v1+v1.5 all tasks, MIB) agent outputs, controller=silence | done 1h31m: 1825/1827 (2 candor pause pre-fix ASR race) |
| 2026-11-14 | 15628183 | gts-schava6-ideas_l40s / inferno | Audio benchmarks (FDB v1+v1.5 all tasks, MIB) agent outputs, controller=laya0 | pending |
| 2026-11-14 | 15629253 | gts-schava6-ideas_l40s / inferno | Score silence benchmark outputs (FDB+MIB own scripts, Mistral judge), afterany 15628182 | done: v1.0 scored; v1.5 behavior skipped (no clean_output.wav); MIB 585/600 judge calls failed (max-model-len 16384 < MIB max_tokens 16384 + prompt) |
| 2026-11-14 | 15629254 | gts-schava6-ideas_l40s / inferno | Score laya0 benchmark outputs (FDB+MIB own scripts, Mistral judge), afterany 15628183 | CANCELLED by Claude (old 16k judge context), replaced by 15637267 |
| 2026-11-14 | 15637263 | gts-schava6-ideas_l40s / inferno | silence: FDB v1.5 clean_output.wav + 2 missing candor pause samples | done 26m, 500 outputs |
| 2026-11-14 | 15637264 | gts-schava6-ideas_l40s / inferno | Rescore silence (judge 32k context, clean ASR), afterok 15637263 | done 1h41m: FDB all scored; MIB prepare refused to overwrite old file (fixed in score.sh) |
| 2026-11-14 | 15637266 | gts-schava6-ideas_l40s / inferno | laya0: FDB v1.5 clean_output.wav + missing samples, afterany 15628183 | CANCELLED by Claude: resubmitted with MIB reruns as 15639222 |
| 2026-11-14 | 15637267 | gts-schava6-ideas_l40s / inferno | Score laya0, afterany 15637266 | CANCELLED by Claude, replaced by 15639223 |
| 2026-11-14 | 15639222 | gts-schava6-ideas_l40s / inferno | laya0: v1.5 clean outputs + candor + MIB samples that overflowed t1 8k context (history now capped at 8 turns), afterany 15628183 | done 50m: all outputs present (MIB 600/600) |
| 2026-11-14 | 15639223 | gts-schava6-ideas_l40s / inferno | Score laya0, afterany 15639222 | done 60m: FDB all scored; MIB ASR crashed after 4/600 (OOM on 23-64 min outputs) |
| 2026-11-14 | 15644556 | gts-schava6-ideas_l40s / inferno | Rescore silence MIB only (ONLY=mib) | done 17m: judge OK; 119 verdicts unparsed (word not label) -> bench/mib_score.py adapter, rescored offline: F1 13.3 |
| 2026-11-14 | 15648661 | gts-schava6-ideas_l40s / inferno | Rescore laya0 MIB only; ASR via bench/mib_asr.py (local attention for files > 10 min) | failed 12m: long files OK, but reverting attention broke the model -> separate long-audio model |
| 2026-11-14 | 15649333 | gts-schava6-ideas_l40s / inferno | Rescore laya0 MIB only (separate local-attention model for >10 min audio) | failed 18m: illegal memory access on a short file; suspect expandable_segments + CUDA-graph decoding, removed |
| 2026-11-14 | 15650016 | gts-schava6-ideas_l40s / inferno | Rescore laya0 MIB only (no expandable_segments) | failed 8m: same crash on 4th file; real cause = wrapper's torch.cuda.empty_cache() vs CUDA-graph decoder, removed |
| 2026-11-14 | 15650207 | gts-schava6-ideas_l40s / inferno | Rescore laya0 MIB only (wrapper without empty_cache) | done 1h25m, no crash; but 163 long files garbled by local attention (cue not found) -> silence-split ASR |
| 2026-11-14 | 15654941 | gts-schava6-ideas_l40s / inferno | Rescore laya0 MIB only: long files (>10 min) split at silences, same model | done 62m: 586/600 scored (14 error steps the judge could not locate in word-chopped transcripts), F1 4.2 |
| 2026-11-15 | 15672230 | gts-schava6-ideas_l40s / inferno | Audio benchmarks, controller=rebut (LLM point/turn checks + Laya yes/no barge-in): all FDB + MIB first 120 | CANCELLED by Claude after 12 min: the 27B ignored PASS and chit-chatted (prompt redone) |
| 2026-11-15 | 15672231 | gts-schava6-ideas_l40s / inferno | Score rebut, afterany 15672230 | CANCELLED by Claude (parent cancelled) |
| 2026-11-15 | 15672324 | gts-schava6-ideas_l40s / inferno | Points-and-rebuttal test (28 items): rebut, silence, laya0 | CANCELLED by Claude before start (prompt redone) |
| 2026-11-15 | 15673244 | gts-schava6-ideas_l40s / inferno | Iteration loop. Debate + candor_pause ran the first rebut (one end-of-turn check at 0.8 s; renamed to tag rebut_v1: caught 0.9 but 20/28 items got a full reply after sentence 1). Code then changed to two-stage turn check (strict at 0.8 s, normal at 1.6 s) = tag rebut; candor_turn_taking hit an ImportError during the edit. Remaining steps (icc, v1.5 x2, MIB 60, debate silence) run tag rebut; debate rebut + candor_pause + candor_turn_taking rerun inside the job via srun --overlap (log overlap_rebut2-15673244.out); debate rebut_v3, rebut_v4 also via overlap; rebut_v5 debate killed at 21/28 when the job ended (deleted, rerun in 15679877) | done |
| 2026-11-15 | 15679877 | gts-schava6-ideas_l40s / inferno | Debate rebut_v6 + rebut_v5; rebut_v6 FDB subsets (candor_pause 40, turn_taking 30, icc 30, v1.5 user_backchannel 30, talking_to_other 30) + MIB 60 | pending |
