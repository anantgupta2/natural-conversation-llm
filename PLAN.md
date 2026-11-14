# Plan: Natural Conversation for LLMs (conv_ai course project)

## Context

Course project (5 authors; proposal PDF in `/storage/scratch1/1/agupta886/conv_ai/`, nothing else exists there yet).
Goal: a small decision-model **controller** reads a user's utterance as it streams and, at each clause boundary,
picks `WAIT / FEED / BACKCHANNEL / INTERJECT`, then routes the reply to Tier 0 (canned), Tier 1 (small LM) or
Tier 2 (large LLM). Claims to test: interjection P/R >= 0.75, lower time-to-first-response, >= 50% of interactions
without the large model, better task completion after clarification.

Decisions from the user (2026-11-14):
- Due in ~3-4 weeks (early-mid Dec). Claude + user build everything on PACE; teammates review/annotate.
- **Zero own money**: no paid APIs. Tier 2 and data generation are self-hosted.
- Jev baseline is replaced by **zero-shot Laya** (open, Jev-compatible API); report Jev as not run.
- Slurm accounts for this project only: `gts-cmaclellan3` and `gts-schava6-ideasci23_dgx`; **any L40S job uses
  `gts-schava6-ideas_l40s` / inferno** (user, 2026-11-14), with 4 CPUs per GPU and `GPU_MEM_UTIL=0.85`.

Facts established during planning:
- **Laya** (`convaiinnovations/laya`, Apache 2.0, `pip install laya` 0.4.31): ModernBERT-large, 421M params,
  512-token context, ~40 ms/call on a T4, no text generation. Input = `state` + typed questions (`choice` with
  label->description criteria); output = per-option probabilities. Base checkpoint is near chance zero-shot and
  ships overconfident, so fine-tuning + temperature refit are required. Two training paths: full RLCD fine-tune
  (repo notebook, built for 2xT4) and gradient-free `agent.fit()` (small head on frozen features, CSV input).
  `laya-serve` exposes `POST /v1/systemone` (+ `/batch`, 64 states).
- **Compute**: `gts-cmaclellan3` has ~257 credits and reaches V100 / RTX6000 (start same day), L40S (~1 day),
  A100 (~4 days). `gts-schava6-ideasci23_dgx` reaches only one 8xH100 DGX node, currently full (est. start
  Nov 26); it has no credit balance listed (appears uncharged).
- Cached in `~/scratch/.cache/huggingface`: Qwen3.8-27B, Qwen3-1.7B, Qwen3-4B (no downloads needed except Laya, ~0.8 GB).
- Reusable: `hierarchical_cot/part1_incontext/slurm/serve_vllm.sbatch` (vLLM server for Qwen3.8-27B; needs
  2xL40S at TP=2 or one 80 GB GPU at TP=1; writes an endpoint file), env `~/r-nisha3-0/llm-env`.

## Revision 2 (2026-11-14, user: "fast full-duplex conversation"): what changes

The system becomes a real full-duplex runtime, not an offline classifier replay. This section overrides the
sections below where they conflict.

- **Two concurrent channels.** `system/duplex.py`: asyncio event loop with a user-input stream and a system-output
  stream running at the same time. Either side can talk while the other is talking. Inputs are timestamped word
  chunks (replayed in real time for evaluation, typed or spoken live for the demo).
- **Controller ticks on every word chunk** (Laya is ~40 ms; a word at 150 wpm is ~400 ms), not only at clause
  boundaries. Clause-boundary calling becomes the ablation.
- **Floor-aware action set** (one Laya call; the question asked depends on who holds the floor):
  - user has the floor: `WAIT / FEED / BACKCHANNEL / INTERJECT / TAKE_TURN`.
    `TAKE_TURN` = the user's turn is semantically complete, respond now. This replaces the silence timeout.
  - system has the floor and the user starts typing/speaking: `CONTINUE` (user is backchanneling) or `YIELD`
    (real barge-in: stop output within one chunk, keep what was already said in the history, listen).
- **FEED = prefix-cache warming (changed 2026-11-14, for user review).** FEED sends the partial utterance to the
  chosen tier as a 1-token request, so vLLM's prefix cache already holds it when the turn is taken; the final
  request then only prefills the new words. No Tier 2 output is ever wasted. Measured as the TTFR difference with
  FEED on vs. off. Full speculative generation (release a pre-generated reply on a hit) is dropped: it needs a
  same-intent check and wastes Tier 2 tokens on misses. Outputs are always streamed.
- **Latency budget** (reported per component): controller <= 50 ms; Tier 0 immediate; Tier 1 first token
  <= 150 ms; Tier 2 first token <= 500 ms after end of turn, lower on a speculation hit.
- **Data additions** (Phase 1): (a) end-of-turn items: complete utterances vs. the same utterance cut at a
  mid-thought pause, for `TAKE_TURN` vs `WAIT`; (b) barge-in items: a system reply in progress plus a user
  chunk that is either a backchannel ("mhm", "right") or a real interruption (correction, new request, "stop").
  About +400 requests; prefix labels grow to roughly 15k.
- **Metrics additions** (Phase 4): floor-transfer offset (time from true end of turn to first system output),
  false cut-in rate (system starts before the user is done), yield accuracy and barge-in stop latency,
  FEED effect on TTFR (on vs. off).
- **Baseline addition**: half-duplex now means silence-timeout endpointing (700 ms after the last word), the
  standard pipeline; it has no interjection, no barge-in handling beyond hard stop.
- **Cost**: about +10 GPU-hours (speculation wastes some Tier 2 tokens; one extra eval pass). Target <= ~55.
- **Schedule**: Phase 3 grows by ~3 days; ablations stay at two (clause-boundary ticking; `agent.fit()` head).
- **Voice (user, 2026-11-14): text core + local voice demo.** All metrics come from the real-time text-stream
  runtime. A demo-only voice front end plugs into the same two channels: streaming open-weight Whisper ASR
  (word chunks in) and a small open TTS (system channel out, stopped mid-sentence on `YIELD`), self-hosted, no
  API. Built last (Phase 5, ~3 days); if time runs out the demo stays text.

## Revision 5 (2026-11-14, user): evaluation = Full-Duplex-Bench + MIB; AMI backchannel labels

Overrides the evaluation parts of Revisions 1-4 and the "text core, voice demo only" decision.
- **Primary benchmarks:** Full-Duplex-Bench v1 (727 items: pause handling, backchannel timing vs. human
  distribution, smooth turn-taking, user interruption; CC BY-NC 4.0) + v1.5 (~500 items: interruption vs. user
  backchannel / talking to others / background speech -> our continue vs. yield) and MIB (600 GSM8K spoken
  solutions with/without an error; interject inside the error window; Apache-2.0) for proactive interjection.
- **The voice front end is now in the evaluated loop:** benchmark audio -> streaming ASR with word timestamps
  (real ASR delay included in every latency) -> controller -> tiers -> TTS placed at its timestamp in output.wav,
  so the unmodified benchmark scripts score it. Deterministic metrics (TOR, frequency, JSD, latency) are
  comparable to published systems (Moshi, Freeze-Omni, Gemini Live, GPT-Realtime, ...); metrics that use a GPT
  judge are re-scored with our open judge and reported as not comparable.
- **Backchannel labels from AMI** (CC BY 4.0, human `bck` dialogue acts with word timings): per-word rows
  "a backchannel starts within a window after this word", mixed with synthetic user-assistant data. AMI is
  4-person meetings, a stated domain gap.
- **Synthetic data still covers** what no public set does: early answers, warnings and clarifying interjections
  with timing labels, corrections outside math, barge-in during real assistant replies, and FEED's effect on TTFR.
- **Baselines:** published FDB / MIB system scores (free to compare), our 700 ms silence timeout, the ModernBERT
  classifier on the same rows, and zero-shot Laya. Revision 3's ablations stand where they still apply (router,
  FEED, per-word ticking); the clarification-specific ones become one sub-type.
- TurnBench, SID-Bench, ProVoice-Bench and FLEXI are optional extras, not planned.
- Sources: notes/BENCHMARKS.md.

## Revision 4 (2026-11-14, user): re-scope away from clarification

User: "I don't want the clarification type of thing" -> "mostly proactive interjection or saying things like hmm,
yeah, ok. It could include clarification." So the headline behaviours are now BACKCHANNELING ("hmm / yeah / ok"
while the user talks) and PROACTIVE INTERJECTION (system cuts in with something useful: correction, early answer,
warning; clarification is one sub-type), on top of fast turn-taking and barge-in. Ambiguity/clarification data
stays as one interjection sub-type, not the centre. Primary benchmarks are being re-chosen for these behaviours
(research pass running); CLAMBER is demoted to an optional clarification sub-test. Revision 3's baseline and
ablation lists are revised after that research returns.

## Revision 3 (2026-11-14): baselines, ablations and eval fixes (from the baseline research pass)

Overrides the baseline/ablation lists in Phases 3-4. All sources were checked by the research pass; links in
`notes/BASELINES.md`.

**Baselines (5):**
1. Half-duplex silence timeout, Tier 2 only (`SilenceController`), swept 300-1500 ms -> latency vs. false-cut-in curve.
2. Half-duplex + clarify-after-turn (no training): at end of turn Tier 2 is prompted to ask a clarifying question
   if needed. Separates "clarifying helps" from "interjecting early helps"; the most important new baseline.
3. Semantic end-of-turn detectors for TAKE_TURN only: Namo-Turn-Detector-v1-English (Apache-2.0, DistilBERT, text)
   off the shelf, and Qwen3-1.7B P(end-of-turn | prefix) per word with a dev threshold (TurnGPT/LiveKit method).
   LiveKit's turn-detector is excluded: its license only allows use inside LiveKit Agents.
4. ModernBERT-large sequence classifier on the same rows (same backbone/latency as Laya; action, tier and
   barge-in heads), plus the backchannel word-list rule for barge-in. Laya's `agent.fit()` head goes in this table.
5. Prompted Qwen3.8-27B per tick: decision quality offline and batched; real per-tick latency reported apart.
Zero-shot Laya (Jev stand-in) stays as one table row, not counted as a baseline. Prompted small LLMs: dropped.
Optional if time: linear probe on Qwen3-1.7B hidden states (Freeze-Omni-style, CPU).

**Ablations (5, ~8-9 GPU-h):** (a) INTERJECT vs. clarify-after-turn inside the full system (task success, time to
correct answer, false interrupts on controls); (b) router: learned vs. Tier-2-only vs. random at matched tier mix vs.
no Tier 0 (judge quality vs. % without Tier 2, threshold swept); (c) FEED (prefix-cache warming) on vs. off
(floor-transfer offset, TTFR); (d) matched controls vs. the same number of unmatched unambiguous requests in
training (false interrupts at fixed recall); (e) per-word vs. clause-boundary ticking.

**User decisions (2026-11-14):** narrow the novelty claim (as below); judge + user simulator from a different
open model family, with 50 hand-labelled items; external test sets = CLAMBER MC + TEN-Turn-TestSet English
(no team-written pairs, no SLUICE-CR). **User, later the same day: use available benchmarks.** So the PRIMARY test
sets are the public ones, and the synthetic test split is secondary (the only source for interjection timing,
matched-control false interrupts and barge-in):
- CLAMBER (data/external/clamber, 3,202 items, `require_clarification` 0/1, MC subset 1,602 = headline):
  each question is streamed word by word; scored on whether and where the controller interjects (no gold
  earliest point, so timing is reported on synthetic only). Lines are JSON strings encoded twice.
- TEN-Turn-TestSet English (data/external/ten, finished / unfinished / wait .txt): unfinished -> must not
  take_turn at the pause; finished -> take_turn; wait commands -> yield when said over the system.
- Judge + user simulator: mistralai/Mistral-Small-3.2-24B-Instruct-2506 (Apache-2.0, not gated, ~55 GB bf16,
  TP=2 on 2x L40S; vLLM flags --tokenizer_mode mistral --config_format mistral --load_format mistral).

**Eval fixes:**
- External test sets: CLAMBER "MC" subset (1,602 balanced require-clarification items; full utterances; no
  license stated, research use, cite) and TEN-Turn-TestSet English (235 finished / 192 unfinished / 100 "wait"
  commands; end of turn and yield). Optional: SLUICE-CR (MIT) for clarifying-question quality.
- Judge and user simulator from a different model family than the generator (candidate: an Apache-2.0
  Mistral-Small ~24B, fit on 2x L40S to be checked); 50 hand-labelled items with agreement reported.
- Lexical-shortcut probe: TF-IDF logistic regression on the same rows; reported whatever it scores.
- Mid-thought pause durations drawn from a distribution instead of a fixed 1.0 s; compare full curves
  (timeout sweep vs. our threshold sweep), not single points.
- Paired bootstrap CIs; 3 controller seeds; all components timed on the same GPU, per-component ms.
- Report the cost of unnecessary clarifying questions on controls.
- Related work: cite Zef-CNP (LLM-generated ambiguous vs. specific queries with counterfactuals; closest to our
  matched controls), CLAMBER, ClariQ, SLUICE-CR, Namo/TEN/LiveKit/Easy-Turn, RouteLLM, Hybrid LLM, MIB, DuplexAct.
  The proposal's "first decision-model turn-taking controller" claim is too broad (Namo, TEN, LiveKit are small
  turn-taking decision models); narrow it to joint ambiguity interjection + turn-taking + barge-in in one
  streaming controller.

## Design choices (kept small on purpose)

- **Text only.** Streaming is simulated by replaying each utterance word by word with timestamps
  (fixed 150 wpm speaking rate). No ASR/TTS. Voice is future work in the report.
- **Models**: controller = Laya (fine-tuned); Tier 1 = Qwen3-1.7B; Tier 2 + data generator + judge + user simulator
  = Qwen3.8-27B. The generator and the judge being the same model is a stated limitation.
- **Controller as one Laya call, two questions** (one forward pass):
  `action` in {wait, feed, backchannel, interject} and `tier` in {t0, t1, t2}. State = dialogue history (truncated
  to fit 512 tokens) + the partial utterance so far.
- **Decision points**: the controller is called at clause boundaries (punctuation or a spaCy-free heuristic:
  conjunctions/commas/pauses) and at end of utterance. Every-word calling is run once as an ablation.

## Repo layout (`/storage/scratch1/1/agupta886/conv_ai/`, git init)

```
data/        gen_dataset.py  label_prefixes.py  verify_sample.py  splits/{train,dev,test}.jsonl
controller/  laya_questions.py  train_laya.py  calibrate.py  thresholds.py
system/      stream.py (word replay)  router.py (tiers)  tiers.py (canned / vLLM clients)  run_dialogue.py
baselines/   half_duplex.py  prompted_llm.py  zeroshot_laya.py
eval/        metrics.py  latency.py  multiturn.py  make_tables.py
slurm/       serve_tier2.sbatch  serve_tier1.sbatch  train_laya.sbatch  eval.sbatch
RUNS.md      job tracker      RESULTS.md   numbers of record
```

## Phase 0 outcome (2026-11-14)

- Gate A resolved: `laya.train.finetune(data, model_dir, out_dir, TrainConfig(...))` (laya 0.4.31) is a
  single-device loop with built-in temperature calibration; rows are JSONL `{state, questions, expected}` with
  `expected = {"action": "<label>", "tier": "<label>"}`. Defaults: 4 epochs, micro_batch 8 x grad_accum 8,
  `loss="rlcd"`; `loss="soft-ce"` is the cheap alternative. Use `shuffle_options=("choice",)` (position prior).
- Schema: `controller/laya_questions.py` (user floor: action 5-way + tier 3-way; system floor: continue/yield).
- Zero-shot smoke (`controller/smoke_zeroshot.py`, 20 hand-written prefixes): user-floor action 7/15, always
  `take_turn` (class prior, as the model card warns); tier 5/12; barge-in continue/yield 4/5.
  **CPU latency 855 ms median (4 cores)**: too slow for per-word ticking, so the controller runs on a GPU in the
  evaluated system; CPU latency is reported as a finding.

## Runtime (built 2026-11-14)

`system/duplex.py` (asyncio session: per-word ticks, pause detection 0.2 s, mid-thought pause 1.0 s, fallback
take-turn 2.0 s, interject -> Tier 1 clarifying question and the user stops; barge-in with per-word
continue/yield), `system/controllers.py` (Laya, Oracle = gold-label ceiling, Silence = half-duplex 700 ms
baseline), `system/tiers.py` (canned Tier 0, streaming vLLM Tier 1/2 with FEED warming, Fake tiers for tests).
Evals run at speed 1.0 (real time). Tests: `data/test_label_prefixes.py`, `system/test_duplex.py`.

## Phases

### Phase 0: setup and feasibility (days 1-2)
1. `git init`, venv (`conv_ai/.venv`: laya, openai client, scikit-learn), download Laya.
2. Smoke on `gts-cmaclellan3`, `--qos=embers`, one V100: zero-shot Laya on 20 hand-written prefixes; record
   latency per call. Confirms the API, the 512-token budget and that a V100 is enough.
3. Read the Laya repo's fine-tune notebook/script and pin the exact data schema and command.
   **Gate A**: if the RLCD fine-tune is not runnable outside Kaggle within a day, use `agent.fit()` first and, as a
   fallback controller, a plain ModernBERT-large sequence classifier on the same data (same size and latency class).

### Phase 1: dataset (days 2-7)
1. `gen_dataset.py` with Qwen3.8-27B (one server job): ~1,200 requests across 6-8 task domains.
   - ~450 ambiguous (types: missing parameter, ambiguous referent, underspecified scope), each with the hidden
     intended reading, the ambiguity span, and a gold clarifying question.
   - ~450 matched unambiguous controls (same request with the detail supplied), so ambiguity is the only difference.
   - ~300 Tier 0/1 items (greetings, acknowledgments, simple factual/chit-chat).
2. `label_prefixes.py`: expand each utterance into clause-boundary prefixes with gold action + tier.
   INTERJECT window = from the first boundary after the ambiguity span is complete to the end of the utterance;
   WAIT before it; FEED at boundaries where enough content exists; BACKCHANNEL at long non-final clause ends.
   Yields roughly 8-10k labeled prefixes.
3. Splits by **request** (and by template/domain for a held-out-domain test slice): 70/15/15.
4. Manual verification: ~150 test items exported to a sheet for teammates; items that fail are fixed or dropped
   and the agreement rate is reported.
   **Gate B (user)**: user reviews 30 sampled items and the label rules before any training.

### Phase 2: controller (days 6-12)
1. `train_laya.sbatch`: fine-tune Laya on train prefixes, one GPU (V100/RTX6000 on cmaclellan3; L40S if memory
   requires). 3 seeds at the final setting only; a tiny sweep (lr x 3) on one seed.
2. `calibrate.py`: per-question temperature refit on dev (the model card says this is required).
3. `thresholds.py`: choose the INTERJECT probability threshold on dev to maximize F1 subject to a
   false-interruption cap on controls (target <= 5%); report the full precision/recall curve.
4. Latency: ms/call on V100 and on CPU, batch 1.

### Phase 3: system and baselines (days 8-14, overlaps Phase 2)
1. `stream.py` + `router.py`: replay words, call the controller at boundaries, act:
   Tier 0 canned table; Tier 1 Qwen3-1.7B (small replies, clarifying questions); Tier 2 Qwen3.8-27B.
   FEED sends the partial context early so the Tier 2 prefix is cached (vLLM `--enable-prefix-caching`).
2. Baselines, all on the same test set and the same hardware:
   - half-duplex: Tier 2 only, called at end of utterance, never clarifies;
   - prompted large LLM: Qwen3.8-27B asked at each boundary to choose the action (same label set);
   - zero-shot Laya (stand-in for Jev), same questions, no fine-tuning.

### Phase 4: evaluation (days 14-20)
1. Controller metrics on test: INTERJECT precision/recall/F1, timing offset in words from the earliest gold
   point, false-interruption rate on controls, action and tier accuracy, held-out-domain slice.
2. Efficiency: time to first response (measured wall clock + simulated speaking time), % of interactions
   with no Tier 2 call, Tier 2 tokens saved.
3. Multi-turn: Qwen3.8-27B user simulator holds the hidden intent and answers clarifying questions; judge scores
   the final answer against the intended reading (task success 0/1). Compared: ours vs. the three baselines on
   the ~70 ambiguous + ~70 control test requests. 50 judged items spot-checked by hand.
4. Ablations (only these two): every-word vs. clause-boundary calling; fine-tuned vs. `agent.fit()` head.
   **Gate C (user)**: review `RESULTS.md` before writing.

### Phase 5: report (days 20-25)
Tables/figures from `eval/make_tables.py`; honest account of the hypotheses (met / not met), limitations
(synthetic data, same model as generator and judge, text only, Jev not run). If interjection misses Gate targets,
the proposal's own fallback applies: report the router's efficiency gains as the main result.

## Compute budget (target <= ~70 GPU-hours total after Revisions 2-3)

| Use | Account / QOS | GPU | Est. |
|---|---|---|---|
| Smokes | gts-cmaclellan3 / embers | 1x V100 | 1 h |
| Data generation (27B server) | gts-schava6-ideas_l40s / inferno | 2x L40S (or 1x H100 on DGX if free) | 2 x 3 h |
| Laya fine-tune: sweep + 3 seeds | gts-cmaclellan3 / inferno | 1x V100 or RTX6000 | 6 h |
| Baselines + system eval (27B + 1.7B + Laya on one job) | gts-schava6-ideas_l40s / inferno | 2x L40S | 2 x 6 h |
| Multi-turn simulation | same job as above where possible | 2x L40S | 2 x 4 h |
| Revision 3 baselines + ablations | gts-schava6-ideas_l40s / inferno | 1-2x L40S | ~12 h |

- The DGX account is used opportunistically: every 27B job is also submittable there as 1x H100 (TP=1);
  whichever starts first runs. No job is submitted to any other account.
- Server jobs are short and batched: all clients for one phase run against one server job, then it is cancelled.
- Check the cmaclellan3 balance (`pace-quota`) before and after Phase 1 to calibrate the real cost; stop and
  report if projected spend exceeds half the balance.
- Every job gets an absolute-path sbatch, a line in `RUNS.md`, and a first-step check before it is called launched.

## Verification

- Phase 0: zero-shot Laya returns probabilities for both questions on 20 prefixes; latency logged.
- Phase 1: schema validator passes on all splits; no request appears in two splits; label rule unit tests
  (ambiguous item has >= 1 INTERJECT prefix, its control has none); manual agreement rate reported.
- Phase 2: fine-tuned dev accuracy clearly above zero-shot and above the majority class; calibration error drops
  after temperature refit.
- Phase 3: `run_dialogue.py` end to end on 5 scripted dialogues with a printed timeline
  (word time, controller action, tier called, response time); each baseline reproduces its expected behavior
  on the same 5.
- Phase 4: `make_tables.py` regenerates every reported number from saved per-item JSONL dumps.

## Open risks

- Laya RLCD fine-tune tooling may be notebook-bound (Gate A fallback above).
- 512-token context limits dialogue history; multi-turn states are truncated from the left.
- L40S queue on cmaclellan3 was ~1 day at planning time; the DGX node is full until late Nov. Data generation
  should be queued on day 1.
