# Natural conversation for LLMs: a full-duplex voice assistant that knows when to speak

Course project (Fall 2026). A cascaded voice assistant (speech recognition -> timing controller -> LLM -> text to
speech) that behaves like a good listener: it says "mhm" at the right moments, knows when the user has finished,
stops when the user talks over it, and **cuts in between the user's points to correct a mistake or push back**.

The question the project ends on: can a small, fast **decision model** make every timing decision, so that the large
LLM only writes the words? We distil the decisions of a 27B LLM controller into Laya (421M) and Qwen3-1.7B, filter the
teacher's labels against ground truth, and compare all of them on Full-Duplex-Bench v1/v1.5, MIB and a debate test.

**Main findings:**
- **Turn-taking and barge-in:** a small decision model (Laya 421M or Qwen3-1.7B, ~20 ms per decision) matches the
  27B LLM controller on Full-Duplex-Bench v1/v1.5, with 80-87% fewer 27B calls.
- **Cutting in to correct mistakes:** this still needs the large model.
  - On MIB, the 27B controller reaches F1 49.7, the best small model (Qwen, enriched + filtered data) 20.5, and the
    best published system 11.
  - Filtering the teacher's labels against ground truth halves Qwen's false alarms but does not raise its recall.
  - Laya does not learn this decision at all.
- **Latency:** a decision takes 20-31 ms median with a small model, vs 228 ms for the 27B. End to end, turn-taking
  (1.28-1.50 s) and responding to an interruption (0.98-1.23 s) are as fast as or faster than with the 27B deciding
  (1.37 s / 1.28 s). See §5.3.

Everything is self-hosted on the PACE cluster (L40S GPUs), with no paid APIs. Every job is logged in `RUNS.md`.

---

## 1. System

```
user audio --ASR (word timestamps)--> controller, at every word / pause / overlap --> action
    user is talking : wait | backchannel ("mhm") | interject (cut in) | take turn
    system talking  : continue | yield (stop talking)
action --> Tier 0 canned text | Tier 1 Qwen3-1.7B | Tier 2 Qwen3.8-27B --> Kokoro TTS --> output audio
```

### 1.1 Decision points (the same for every controller)

The controller (`system/controllers.py`, `RebutController`) asks one yes/no question at three kinds of moment:

| Moment | Question | Name |
|---|---|---|
| The user finishes a sentence while still speaking | Should the assistant cut in now, to correct a mistake or push back? | `Q_REBUT` (cut in) |
| The user pauses: 0.8 s ("short"; 0.4 s after a question), and again at 1.4 s ("long") | Have they finished their turn? | `Q_DONE` (turn end) |
| The user speaks while the assistant is talking | Is this speech asking the assistant to stop or change? | `Q_ADDRESSED` (yield) |

Fixed rules around these questions:
- After a cut-in, the next sentence check is skipped (no barrage of rebuttals), and only a long pause or a question
  can end that turn.
- A reply that has not started playing is cancelled if the user resumes.
- "Quick yield": non-backchannel user speech within 1.5 s of the assistant starting its reply means the reply was
  premature, so the assistant yields with no model call.
- Overlap words the assistant did not yield to are dropped from the user's turn ("drop ignored overlap").
- Backchannels: when a sentence-end check decides not to cut in, the assistant says a short "mhm / yeah / okay /
  right", unless the sentence was a question, the assistant is still speaking, or it backchannelled only a few words
  ago.

### 1.2 Who answers the questions

| System | Decides `Q_REBUT` / `Q_DONE` / `Q_ADDRESSED` | Writes the words |
|---|---|---|
| **v10** (`rebut_v10`) | Qwen3.8-27B, prompted (greedy) | Qwen3.8-27B |
| **Laya** (`rebut_laya:<ckpt>`) | fine-tuned Laya, 421M, in-process (~20 ms) | Qwen3.8-27B, only after a "yes" |
| **Qwen** (`rebut_qwen:<ckpt>`) | fine-tuned Qwen3-1.7B LoRA, served by vLLM (~20 ms) | Qwen3.8-27B, only after a "yes" |
| Silence baseline | 0.7 s of silence ends the turn; never cuts in | Qwen3.8-27B |
| Zero-shot Laya (`laya0`) | Laya without fine-tuning | Qwen3.8-27B |

v10 is the result of ten prompt iterations (`bench/run_synthetic.py` documents each version and why it changed). Its
prompts live in `bench/audio_sim.py` (`CHECK_PROMPT_DEBATE2`, `TURN_PROMPT_STRICT` / `TURN_PROMPT`,
`YIELD_PROMPT_V2`). The small decision models answer the same three questions, phrased as Laya yes/no questions
(`controller/laya_questions.py`), on the same "state text": the last 4 turns of history plus the user's words in
progress (and, for `Q_ADDRESSED`, the assistant's words spoken so far).

Thresholds: each decision model outputs p(yes). The threshold for each question is tuned on the held-out split to
maximise balanced accuracy against the teacher's labels (search over 0.05-0.95). It is stored in the checkpoint's
`thresholds.json`.

### 1.3 Models and serving

| Component | Model | Where |
|---|---|---|
| ASR | NVIDIA Parakeet-TDT 0.6B v2 (word timestamps; the ASR both benchmarks use for scoring) | in-process, GPU |
| Tier 2 LLM / teacher | Qwen3.8-27B, vLLM, TP=2 on 2 L40S, thinking off | `slurm/serve_tiers.sbatch` |
| Tier 1 LLM / Qwen decision model | Qwen3-1.7B (+ LoRA adapter `dec`), vLLM on the third L40S | `slurm/serve_tiers.sbatch` (`T1_EXTRA`) |
| TTS | Kokoro-82M | in-process |
| Judge (benchmarks that use GPT-4o) | Mistral-Small-3.2-24B-Instruct, vLLM (served under the GPT model names) | `slurm/serve_judge.sbatch` |

---

## 2. Evaluation pipeline

### 2.1 Simulator (`bench/audio_sim.py`, `bench/run_audio.py`)
- The benchmark's user audio is transcribed once with Parakeet (word timestamps, cached).
- Each word reaches the controller at word end + 0.3 s (streaming ASR lag).
- From there a simulated clock advances by the real measured costs: controller milliseconds, LLM time to first
  token, and TTS time to first audio.
- The system's speech segments are rendered with Kokoro into `output.wav` on the input clock, in the exact layout
  each benchmark expects. Its official scoring scripts then run unchanged.

Protocol details that matter:
- **FDB outputs are cut to exactly the input length.** The reference clients record only that long. Longer
  outputs scored every system's pause handling as ~1.0.
- **MIB uses its halt protocol.** The user stream pauses while the system speaks and resumes 2 s after it stops.
- **Stalled simulations are rerun.** A shared-filesystem hang can make a measured TTFT include the whole hang (up
  to 940 s). `bench/stalls.py` finds samples with TTFT > 5 s or synthesis delay > 1.5 s; they are deleted and
  rerun at concurrency 1 before scoring (typically 5-11 of 2,323 samples per system).

### 2.2 Benchmarks
- **Full-Duplex-Bench v1** (`third_party/fdb`): pause handling (candor, synthetic; takeover rate, lower is better);
  turn-taking (candor; takeover rate and latency); backchannel (ICC; JSD to human timing, frequency, takeover rate);
  user interruption (synthetic; judge score 0-5, takeover rate, latency).
- **Full-Duplex-Bench v1.5**: overlap behaviour for user interruption, user backchannel, talking to someone else,
  and background speech. For each: share of responses classed respond / resume, stop and response latency.
- **MIB** (`third_party/mib`, GSM8K full-duplex split, 600 items): a user reads a step-by-step math solution aloud
  (built from MR-GSM8K, i.e. GSM8K **test**). The system should interject inside the error window when a step is
  wrong and stay quiet otherwise. Precision, recall and F1 of interjections; latency.
- **Debate test** (`data/debate/items.jsonl`, `bench/run_debate.py`): 28 hand-written items, each 3-4 spoken
  points:
  - 10 items with one factual error: the system should cut in right after it (caught = an interjection between the
    error sentence's start and 3 s after its end);
  - 8 one-sided opinions: pushing back is allowed;
  - 10 neutral: the system should stay quiet until the end.

  The user voice is Kokoro (`am_michael`) with 0.6 s between sentences.

Judge note: where FDB/MIB use GPT-4o as judge we use Mistral-Small-3.2. Two adapters handle its output format (bold
markdown in FDB's interruption rating; verdict words instead of labels in MIB), and the scoring logic is unchanged
(`bench/fdb_evaluate.py`, `bench/mib_score.py`). These numbers are therefore **not directly comparable** to
published GPT-judged numbers. All latencies include the simulated ASR delay. Scoring: `bench/score.sh <tag>`;
tables: `bench/summarize.py`; decision counts and latency: `bench/efficiency.py`.

---

## 3. Training data for the decision models (data curation)

No benchmark data is used for training. MIB is built from GSM8K test, so all math items here come from GSM8K
**train**. No FDB or MIB logs are used.

### 3.1 Distillation from v10 (`data/gen_distill.py`, run in `slurm/serve_tiers.sbatch`)

**Stage 1: items.** The 27B writes spoken user monologues (temperature 0.9), 4-7 sentences each, on 60 topics:

| Kind | Instruction |
|---|---|
| `fact_err` | exactly one sentence (not the first) states a misconception or factual error as true |
| `fact_ok` | interesting facts, all correct |
| `opinion` | a one-sided, debatable opinion stated as obvious |
| `neutral` | a personal story or plans, ending with a request; nothing that could be called a mistake |
| `math_err` | a student explains a GSM8K-train solution aloud and makes one calculation mistake in a middle step, carried through |
| `math_ok` | the same with every step correct |

Plus the 980 short user requests generated earlier for the project (`data/raw`: simple requests, requests with a
mid-thought pause, ambiguous requests).

**Stage 2: teacher labels.** Each item is walked sentence by sentence exactly as the simulator would, asking v10's
**exact prompts** at temperature 0:
- `Q_REBUT` at every sentence end. On "cut in", the interjection joins the history and the skip-one-check rule
  applies.
- `Q_DONE` short and long at every sentence end, and at the mid-thought pause of the `data/raw` pause items.
- `Q_ADDRESSED` on overlap contexts: the assistant's reply (or interjection), cut at a random word, overlapped by
  speech of 6 kinds:
  - side talk to another person, background remark, real interruption, the user going on with their point
    (all written by the 27B);
  - the user's next sentence;
  - fixed backchannels.

  Each overlap is labelled at word prefixes 1, 2, 3, 5 and all.

**Stage 3: rows.** One row = (state text, question, teacher's yes/no). Split by item (md5 of the item id, 15% dev).

### 3.2 Human turn ends (`data/ami_turnend.py`)
AMI Meeting Corpus (CC BY 4.0), official train/dev partition. A decision point is a speaker's last word before a
silence of at least 0.8 s (short) or 1.4 s (long). The label is "done" if another speaker takes the floor next, and
not done if the same speaker continues. Backchannels neither end a silence nor take the floor. 6,000 train / 1,500
dev rows, natural label balance.

**Data v1** (frozen as `data/distill/train_all_v1.jsonl` / `dev_all_v1.jsonl`): 75,672 train / 14,690 dev rows.
Train has 58,433 `Q_ADDRESSED`, 4,108 + 2,896 `Q_DONE` (long + short; teacher), 6,000 `Q_DONE` (AMI) and 4,235
`Q_REBUT` rows. Only 6% of rows are the cut-in decision.

### 3.3 Enrichment (`data/gen_distill.py --counts ... --rebut-only --new-rows`, `slurm/gen_distill_v2.sh`)
After the first results, the weak decision was clearly "cut in" (low recall on MIB), for two reasons:
- **Too few rows:** only 4,235 cut-in rows.
- **Wrong error types:** our math errors were all arithmetic slips, while MIB's errors are mostly reasoning slips.

2,250 new items:
- `math_err_mix`: 1,200 GSM8K-train solutions, 5-10 spoken sentences. Each makes one mistake, the type cycling over:
  - an arithmetic slip;
  - a misread quantity;
  - a wrong operation;
  - a forgotten part of the problem;
  - a unit or rate error;
  - a misapplied relation ("twice as many").
- More of the existing kinds: 600 `math_ok` (5-10 sentences), 300 `fact_err`, 150 `fact_ok`.
- Labels: `Q_REBUT` only, along the same walk, with v10's prompt at temperature 0.
- Result: +11,618 train / +2,006 dev cut-in rows. Data v2 = v1 + these (87,290 / 16,696 rows).

### 3.4 Teacher filtering (`data/filter_teacher.py`, `slurm/filter_teacher.sh`)
The teacher is wrong a lot on cut-ins. It says "cut in" on 15-18% of sentences in **correct** math solutions and on
~50% of sentences in correct-fact monologues, which matches v10's 53% false-alarm rate on error-free MIB items. A
student trained on these labels learns the false alarms. Rule: **never train on the teacher's wrong behaviour**. Every
teacher label that contradicts what we know by construction is **dropped, never relabelled**:

| Rows | Ground truth | Dropped |
|---|---|---|
| `Q_REBUT` on items with no mistake (`math_ok`, `fact_ok`, `neutral`, all `data/raw` requests) | no mistake exists | every "cut in" |
| `Q_REBUT` on error items (`fact_err`, `math_err`, `math_err_mix`), sentence j, mistake sentence e | cut in at e or e+1 | "cut in" at j < e; "wait" at j = e or e+1; j > e+1 kept |
| `Q_REBUT` on error items whose mistake could not be located | unknown | all |
| `Q_ADDRESSED` with side talk, background speech, backchannel | keep talking | "yield" |
| `Q_ADDRESSED` with a real interruption | stop | "keep talking" |
| `Q_DONE` at a mid-thought pause | not done | "done" |
| `opinion` items; user going on / next sentence; other `Q_DONE`; AMI rows | no ground truth, or human labels | nothing |

**Locating the mistake sentence e:**
- The 27B sees the numbered sentences of the whole item offline, plus the problem and reference solution for
  `math_err_mix` (re-derived from the item's seed).
- It is told exactly one sentence contains the mistake, checks each one, and answers `ANSWER: <n>`.
- 3 samples at temperature 0.7; e is kept only if at least 2 agree.
- Spot checks: agreed locations are correct.
- Many generated "error" items contain no clear error (the generator did not plant one). The 27B then cannot settle on
  a sentence, and the item's cut-in rows are all dropped.

**Locating results:** a mistake was located in 57/150 `fact_err`, 85/150 `math_err` and about 44% of
`math_err_mix` items. In the rest, the generator mostly did not plant a clear mistake. Spot check: a "misread
quantity" item whose arithmetic is fully correct (750 afternoon campers = 3/4, so 250 in the morning, 1,000 soccer
campers, 2,000 in total).

**What the filter removed from the training split** (full counts in `data/distill/_stats_v2f.json`):

| Rows | Before | Kept |
|---|---|---|
| Cut-in rows on items with no mistake | 6,765 | 5,529 (1,236 false "cut in" dropped) |
| Cut-in rows before the mistake | 1,945 | 1,657 (288 early "cut in" dropped) |
| Cut-in rows at the mistake or the next sentence | 750 | 591 (159 missed-mistake "wait" dropped) |
| Cut-in rows after the mistake / on opinions | 816 / 406 | all |
| Cut-in rows of error items with no located mistake | 5,171 | 0 |
| Yield rows: background / side talk / backchannel | 11,864 / 11,877 / 6,768 | 10,615 / 11,339 / 6,759 |
| Yield rows: real interruption | 11,810 | 11,752 |
| Pause rows at a mid-thought pause | 296 | 285 |

| Data | Training rows | Cut-in rows | of which "cut in" |
|---|---|---|---|
| v1 | 75,672 | 4,235 | 1,118 |
| v2 (enriched) | 87,290 | 15,853 | 3,927 |
| **v2f (enriched + filtered)** | 78,571 | 8,999 | 1,360 |

Dev: `dev_all_v2f.jsonl`, 15,143 rows, filtered the same way. More than half of v2's "cut in" labels contradicted
ground truth, so the clean positive set grows only from 1,118 to 1,360.

---

## 4. Training the decision models

| | Laya (`controller/train_laya.py`) | Qwen3-1.7B (`controller/train_qwen_dec.py`) |
|---|---|---|
| Base | `convaiinnovations/laya`, 421M | `Qwen/Qwen3-1.7B` |
| Method | full fine-tune, `laya.train.finetune`, loss `rlcd`, lr 2.5e-5, seed 0 | LoRA r 16, alpha 32, dropout 0.05 on all attention and MLP projections; lr 2e-4 cosine, 3% warm-up; batch 16 x 2 accumulation; bf16 |
| Input | Laya's state text + yes/no question | chat: system = question and its yes/no criteria, user = state text; thinking off |
| Loss | Laya's built-in | 2-way cross-entropy between the "Yes" and "No" logits at the answer position |
| Epochs | 2 (a checkpoint is kept after every epoch) | 2 (adapter saved and evaluated after every epoch) |
| Cost | ~19 min / epoch, 1 L40S | ~85 min / epoch, 1 L40S |
| Serving | in-process | Tier-1 vLLM with `--enable-lora`; p(yes) from the first token's top-20 logprobs, exact "Yes"/"No" tokens |

Held-out agreement for every checkpoint: `controller/eval_distill.py` (Laya) or in-run (Qwen). Both report balanced
accuracy per question and label source (teacher vs AMI humans) and write `thresholds.json`.

---

## 5. Results

Sources: `runs/FINAL_TABLE_2026-11-17.md` (all numbers below), `runs/scores_final_2026-11-17.txt`,
`runs/efficiency_2026-11-17.jsonl`, `RUNS.md`.

### 5.1 Data v1 (unfiltered teacher labels)

**Held-out agreement with the teacher** (balanced accuracy, 0.5 = chance):

| Decision | Laya 0-shot | Laya 1 ep | Laya 2 ep | Laya 4 ep | Qwen 0-shot | Qwen 1 ep | Qwen 2 ep |
|---|---|---|---|---|---|---|---|
| Cut in now? | 0.51 | 0.70 | 0.76 | 0.75 | 0.65 | 0.77 | **0.81** |
| Speech meant for me? | 0.51 | 0.94 | 0.94 | 0.95 | 0.58 | 0.94 | **0.95** |
| User done, short / long pause (teacher) | 0.49 / 0.51 | 0.83 / 0.74 | 0.83 / 0.79 | 0.84 / 0.78 | 0.58 / 0.51 | 0.86 / 0.80 | **0.87 / 0.80** |
| User done, short / long pause (AMI humans) | 0.52 / 0.52 | 0.70 / 0.64 | 0.68 / 0.66 | 0.67 / 0.65 | 0.55 / 0.51 | 0.67 / 0.60 | **0.71 / 0.66** |

Training helps both models far beyond zero-shot. Qwen after 2 epochs is best or tied on every decision.

**Benchmarks:**

| | v10 (27B) | Laya 1 ep | Laya 4 ep | Qwen 1 ep | Qwen 2 ep | Silence | Laya 0-shot |
|---|---|---|---|---|---|---|---|
| Debate: errors caught | **0.9** | 0.3 | 0.4 | 0.8 | 0.7 | 0 | n/a |
| Debate: neutral false cut-in (lower better) | **0.0** | 0.3 | 0.3 | 0.2 | **0.0** | 0 | n/a |
| Pause takeover, candor / synthetic (lower better) | 0.213 / 0.080 | 0.208 / 0.080 | 0.199 / 0.095 | **0.176** / 0.066 | 0.213 / **0.036** | 0.241 / 0.197 | 0.968 / 0.993 |
| Backchannel takeover (lower better) | **0** | 0.018 | **0** | 0.055 | 0.055 | 0.091 | 0.891 |
| Interruption judge (0-5) | 4.54 | **4.57** | 3.80 | 4.41 | 4.47 | 4.56 | 2.85 |
| v1.5 user interruption: respond | **0.88** | 0.81 | 0.57 | 0.81 | 0.79 | 0.78 | 0.49 |
| v1.5 user backchannel: respond (lower better) | 0.04 | 0.09 | 0.12 | **0.03** | 0.07 | 0.51 | 0.18 |
| v1.5 talking to other: respond (lower better) | 0.25 | 0.23 | 0.24 | **0.14** | 0.21 | 0.67 | 0.54 |
| v1.5 background speech: respond (lower better) | 0.50 | 0.47 | 0.45 | **0.43** | **0.43** | 0.75 | 0.49 |
| **MIB F1 %** (best published 11) | **49.7** | 10.8 | 14.1 | 19.0 | 18.7 | 12.9 | 4.2 |
| MIB precision / recall % | 48.9 / 50.5 | 14.3 / 8.7 | 15.9 / 12.7 | 18.0 / 20.0 | 19.9 / 17.7 | 15.0 / 11.3 | 4.6 / 3.8 |

(Laya 2 and 3 epochs: `runs/FINAL_TABLE_2026-11-17.md`. Both are worse than epoch 1 on the benchmarks.)

**Efficiency** (all 1,853 FDB + MIB + debate simulations per system):

| | v10 | Laya 1 ep | Qwen 2 ep |
|---|---|---|---|
| Timing decisions by the small model | 0 | 18,052 | 16,552 |
| Timing decisions by the 27B | 19,981 | 0 | 0 |
| 27B calls in total | 19,981 | 3,421 (-83%) | 4,073 (-80%) |
| Decision time, median / p95 | n/a | 24 / 292 ms | 20 / 299 ms |

**Reading:**
- **Turn-taking** (pauses, backchannels, barge-in): every trained small model is at v10's level, and Qwen has the
  best pause handling. The 27B is not needed for these decisions, which cuts its calls by ~80%.
- **Cutting in to correct:** Laya stays near the silence baseline. Qwen catches 7-8 of 10 debate errors (v10: 9) and
  beats the best published MIB system (19 vs 11), but stays far below v10 on MIB (19 vs 50). Most of its MIB cut-ins
  fall outside the error window.
- **Epochs:** Laya is best after 1 epoch and overfits after that, even while held-out agreement rises. Qwen at 1 and
  2 epochs is a wash.

### 5.2 Data v2f (enriched + filtered teacher labels)

Same recipes, trained on `train_all_v2f.jsonl`. Every epoch is benchmarked. Sources:
`runs/FINAL_TABLE_v2f_2026-11-18.md`, `runs/scores_final_v2f_2026-11-17.txt`,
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

### 5.3 Latency

All latencies are measured on the simulated clock with real measured costs: a fixed 0.3 s streaming-ASR delay,
the controller's own time, the 27B's time to first token, and Kokoro's time to first audio (§2.1). Sources: the
score files above, `runs/efficiency*_2026-11-17.jsonl` and `runs/efficiency_v10_latency.jsonl`
(`bench/efficiency.py`), and `runs/debate/<tag>_summary.json`.

**Per-decision time** (all 1,853 simulations of each system):

| | Decided by | Median | p95 |
|---|---|---|---|
| v10 | 27B LLM (time to first token of its decision) | 228 ms | 439 ms |
| Laya, v1 data 1 ep / v2f 1 ep / v2f 2 ep | Laya 421M, in-process | 24 / 31 / 25 ms | 292 / 246 / 245 ms |
| Qwen, v1 data 1 ep / 2 ep | Qwen3-1.7B LoRA, vLLM | 21 / 20 ms | 314 / 299 ms |
| Qwen, v2f 1 ep / 2 ep | Qwen3-1.7B LoRA, vLLM | 21 / 19 ms | 236 / 249 ms |
| Silence baseline | rule: 0.7 s of silence | n/a | n/a |

A small decision model is ~10x faster per decision than asking the 27B (median 20-31 ms vs 228 ms). The 27B is still
called to write the words after a "yes", so its time to first token remains part of every reply's latency.

**End-to-end latencies (seconds; lower is better unless noted):**

| | v10 | Laya v1 1 ep | Laya v2f 1 ep | Laya v2f 2 ep | Qwen v1 1 ep | Qwen v1 2 ep | Qwen v2f 1 ep | Qwen v2f 2 ep | Silence | Laya 0-shot |
|---|---|---|---|---|---|---|---|---|---|---|
| FDB v1 turn-taking: user stops -> system speaks | 1.37 | 1.50 | 1.37 | 1.30 | **1.28** | 1.35 | 1.32 | 1.35 | 1.31 | 0.04* |
| FDB v1 user interruption: interruption -> response | 1.28 | 1.11 | **0.98** | 1.04 | 1.11 | 1.10 | 1.08 | 1.23 | 1.35 | 0.34* |
| FDB v1.5 user interruption: stop latency | 0.99 | 0.83 | 0.92 | 0.89 | 0.80 | 0.80 | 0.89 | 0.96 | **0.51** | 1.61 |
| FDB v1.5 user interruption: response latency | 1.48 | 1.44 | **1.41** | **1.41** | 1.48 | 1.46 | **1.41** | 1.51 | 1.80 | 2.63 |
| Debate: error end -> correction (median, caught items) | 0.44 | 0.66 | 0.56 | n/a (none caught) | **0.43** | 0.48 | 0.65 | 0.45 | n/a | n/a |
| Debate: user's last point -> reply (median) | 1.27 | 1.54 | 1.37 | 1.49 | 1.54 | 1.58 | 1.58 | 1.54 | 0.43 | n/a |
| MIB: mean detection latency of interjections | 5.2 | 16.3 | 24.7 | 32.4 | **5.0** | 11.2 | 17.1 | 15.6 | 10.4 | 49.1 |

\* Zero-shot Laya answers almost immediately because it takes the turn at nearly every pause (pause takeover 0.97),
so its low latency is not a useful number.

**Reading:**
- **Turn-taking and interruptions:** with a small decision model, the system responds as fast as or faster than v10:
  turn-taking 1.28-1.50 s vs 1.37 s; responding to an interruption 0.98-1.23 s vs 1.28 s. A trained turn-end decision
  answers within the same 0.8 s / 1.4 s pause checks without waiting for the 27B to decide.
- **Stopping when interrupted:** the silence baseline stops fastest (0.51 s) because it yields to any speech, but it
  also wrongly stops for 51% of backchannels and 67-75% of side or background speech. The trained models stop in
  0.80-0.96 s while ignoring most of those.
- **Corrections:** when a model does catch a debate error, it cuts in about 0.4-0.7 s after the wrong sentence ends,
  as fast as v10. On MIB, only v10 and Qwen v1 1 ep detect errors within ~5 s on average. The filtered Qwen models
  are more conservative and cut in later (16-17 s), which also costs MIB credit when the interjection lands outside
  the error window.

## 6. Problems found and fixed (each invalidated results that were then rerun)

| Problem | Effect | Fix |
|---|---|---|
| FDB outputs longer than the input | pause takeover ~1.0 for every system | outputs cut to input length (`bench/truncate_fdb.py`), rescored |
| TTS synthesis-time cache | the first "mhm" of a cold process took 10-48 s, a fake pause-handling win | Speaker warms up and re-measures slow synths; 488 samples rerun |
| Shared-filesystem hangs | TTFT up to 940 s inside simulations | `bench/stalls.py` deletes and reruns affected samples |
| MIB ASR `--skip-existing` | stale transcripts for rerun items | `bench/score.sh` drops ASR older than `output.wav` |
| Judge format (Mistral) | FDB interruption scorer looped forever; MIB verdicts unparsed | format adapters, scoring logic unchanged |
| Qwen p(yes) parsing | tokens were stripped, so a low-ranked " No" overwrote "No": p 0.01 read as 0.98 | exact-token lookup; first Qwen benchmark runs discarded |
| Mislabelled Laya checkpoints | assumed epoch length was wrong | renamed; trainer now keeps a checkpoint after every epoch |
| `sbatch --export` splits at commas | a job ran with a truncated command | commands with commas go in a script file |

---

## 7. Data in this repo (`data/release/`, gzipped)

| File | Rows | What |
|---|---|---|
| `distill_train_all_v2f.jsonl.gz` | 78,571 | final training rows (filtered teacher labels + AMI), what the v2f models were trained on |
| `distill_dev_all_v2f.jsonl.gz` | 15,143 | final held-out rows, same format |
| `distill_gen.jsonl.gz` | 3,150 | the generated monologues (item id, kind, text) |
| `distill_error_idx.jsonl.gz` | 1,800 | located mistake sentence per error item (3 votes + agreed index) |
| `ami_turnend_{train,dev}.jsonl.gz` | 6,000 / 1,500 | AMI human turn-end rows (CC BY 4.0, derived from the AMI Meeting Corpus) |

Row format: `{"state", "questions": {q: question}, "expected": {q: bool}, "meta": {source, item_id, kind, q, ...}}`.
Unpack with `gunzip -k data/release/*.gz` and copy to `data/distill/` and `data/ami_turnend/` under the names the
scripts use (`train_all_v2f.jsonl`, `dev_all_v2f.jsonl`, `gen.jsonl`, `error_idx.jsonl`, `train.jsonl`, `dev.jsonl`).
Benchmark data (FDB, MIB, AMI audio and annotations) is not included; see `notes/BENCHMARKS.md` for the sources.

## 8. Reproduce

```bash
# data
sbatch --export=ALL,RUN="bash slurm/gen_distill_v2.sh" slurm/serve_tiers.sbatch      # items + teacher labels
python data/ami_turnend.py                                                          # human turn ends
sbatch --export=ALL,RUN="bash slurm/filter_teacher.sh" slurm/serve_tiers.sbatch     # filter -> *_v2f.jsonl
# decision models
sbatch --export=ALL,NAME=distill_v2f,EPOCHS=2,TRAIN=data/distill/train_all_v2f.jsonl,DEV=data/distill/dev_all_v2f.jsonl slurm/train_qwen_dec.sbatch
sbatch --export=ALL,NAME=distill_v2f,EPOCHS=2,TRAIN=data/distill/train_all_v2f.jsonl,DEV=data/distill/dev_all_v2f.jsonl slurm/train_laya.sbatch
sbatch --export=ALL,CKPT=distill_v2f_ep1,FROM=distill_v2f/checkpoint_ep1,DEV=data/distill/dev_all_v2f.jsonl slurm/eval_laya.sbatch
# benchmarks for one controller (see RUNS.md for the exact RUN strings): run_debate.py, run_audio.py per FDB task and
# MIB inside slurm/serve_tiers.sbatch (Qwen: T1_EXTRA="--enable-lora --max-lora-rank 16 --lora-modules dec=<adapter>"),
# then bench/stalls.py and bench/score.sh <tag> inside slurm/serve_judge.sbatch; tables: bench/summarize.py,
# bench/efficiency.py
```

Layout:
- `system/`: controllers, tiers, duplex session.
- `bench/`: simulator, benchmark runners, scoring.
- `controller/`: questions, training, evaluation.
- `data/`: generators, filters, AMI.
- `slurm/`: job scripts.
- `runs/`: outputs (git-ignored except the final tables).
- `notes/`: benchmark and baseline sources.
