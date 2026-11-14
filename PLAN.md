# Natural Conversation for LLMs: plan

Course project, due early-mid December 2026. **Keep it simple** (user, 2026-11-14): one controller, two
benchmarks, few baselines, few ablations. Earlier plan versions are in git history (`runs/PLAN_rev5_before_simplify.md`).

## Goal

A voice assistant that behaves like a good listener: it says "mhm / yeah / ok" at the right moments, cuts in on
its own when it has something useful to say (a correction, a clarifying question), knows when the user is done,
and stops when the user talks over it. A small fast decision model makes these timing decisions; a cheap or an
expensive LLM writes the words.

Claims to test:
1. Backchannel, turn-taking and barge-in quality on Full-Duplex-Bench comparable to published full-duplex systems.
2. Proactive interjection on MIB better than published systems (best published F1 is 11%).
3. Most turns handled without the large model, with low time to first response.

## System

```
audio -> Whisper ASR (word timestamps) -> Laya controller, every word -> action
   user talking : wait | backchannel | interject | take_turn     (feed = warm the LLM's cache, built in)
   system talking: continue | yield
action -> Tier 0 canned text | Tier 1 Qwen3-1.7B | Tier 2 Qwen3.8-27B -> open TTS -> output.wav at its timestamp
```

- Controller: Laya (convaiinnovations/laya, 421M, Apache-2.0), fine-tuned with `laya.train.finetune`; ~40 ms
  per decision on GPU (855 ms on CPU, so GPU only). Zero-shot it always says take_turn, so fine-tuning is required.
- Everything self-hosted on PACE; no paid APIs.
- Built and tested: `system/` (duplex session, controllers, tiers), `controller/` (questions, training),
  `eval/controller_metrics.py`, `data/` (generator, labeler, filter, review sample).
  Still to build: ASR in / TTS out wrapper around `system/duplex.py` for the benchmarks.

## Data

- **Synthetic (generated 2026-11-14 with Qwen3.8-27B):** 591 ambiguous/control request pairs (clarifying
  interjection), 153 end-of-turn items with a mid-thought pause, 90 barge-in sets (continue vs. yield),
  208 simple requests. LLM consistency filter running (job 15626101).
- **To add:** synthetic "user makes a mistake mid-sentence" items (the correction interjection MIB tests,
  outside math too), and **AMI** human backchannel labels (CC BY 4.0) for backchannel timing.
- Gate B: user reviews 30 sampled items (`data/verify_sample.py`) before training.

## Evaluation

- **Full-Duplex-Bench v1 + v1.5** (downloaded to `data/external/fdb`, code in `third_party/fdb`): pause
  handling, backchannel timing, turn-taking latency, user interruption, interruption vs. user backchannel.
  The system produces `output.wav`; the benchmark's own scripts score it.
- **MIB** (downloading to `data/external/mib`, code in `third_party/mib`): interject inside the error window
  of a spoken math solution; precision/recall/F1 and latency.
- Where the benchmarks use a GPT judge, we use Mistral-Small-3.2-24B (downloaded) and mark those numbers
  as not directly comparable. Latencies include real ASR delay.
- Efficiency: % of turns without Tier 2, time to first response (from our runtime logs).

## Baselines

1. Silence timeout (700 ms), Tier 2 only: the standard pipeline.
2. Zero-shot Laya (no fine-tuning; also stands in for the paid Jev model).
3. Published systems on the same benchmarks (Moshi, Freeze-Omni, Gemini Live, GPT-Realtime, MIB agents).

## Ablations

1. Router off: every reply from Tier 2 (cost and latency effect of the tiers).
2. Backchannel labels: simple rule vs. AMI human labels.

## Schedule

| Week | Work |
|---|---|
| Nov 14-20 | Finish data (filter, correction items, AMI); Gate B review; fine-tune Laya |
| Nov 21-27 | ASR/TTS wrapper; run Full-Duplex-Bench + MIB; baselines |
| Nov 28-Dec 4 | Ablations; demo; fix whatever broke |
| Dec 5-12 | Report |

## Compute

- L40S jobs: `gts-schava6-ideas_l40s` / inferno (4 CPU per GPU, vLLM `--gpu-memory-utilization 0.85`).
  Other GPUs: `gts-cmaclellan3`; H100 DGX: `gts-schava6-ideasci23_dgx` when free. Nothing else.
- Budget ~40 GPU-hours. Each LLM job serves the model, runs its client, and exits (`slurm/serve_and_run.sbatch`).
- Every job is listed in `RUNS.md`.
