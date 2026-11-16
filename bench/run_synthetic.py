"""End-to-end test of our own pipeline on the synthetic split: real-time duplex sessions with real LLM tiers.

python bench/run_synthetic.py --controller silence|laya0|oracle|laya:<ckpt> --split dev [--concurrency 6] [--limit N]
Writes runs/synthetic/<controller>_<split>.jsonl (one outcome per utterance / interruption) and prints a summary:
TTFR (median/p90 from end of utterance), % turns without Tier 2, false cut-ins at mid-thought pauses, interjections
on ambiguous vs. unambiguous utterances, fallbacks, barge-in yield accuracy and stop latency, controller ms.
"""
import argparse, asyncio, json, os, statistics, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "data"))
from system.controllers import LayaController, OracleController, SilenceController  # noqa: E402
from system.duplex import run_bargein, run_user_turn  # noqa: E402
from system.tiers import LLMTier, canned  # noqa: E402


def utterances(items):
    """(kind, role, history, words, mid_pause_after, meta) per utterance to replay."""
    for it in items:
        hist = [(h["speaker"], h["text"]) for h in it.get("history", [])]
        k = it["kind"]
        if k == "ambiguous":
            yield dict(item_id=it["item_id"], role="ambiguous", hist=hist, words=it["request"].split(), gold_tier=it["tier"],
                       earliest=it["label_meta"]["earliest_interject"])
            yield dict(item_id=it["item_id"], role="control", hist=hist, words=it["control"].split(), gold_tier=it["tier"])
        elif k == "endturn":
            yield dict(item_id=it["item_id"], role="endturn", hist=[], words=it["request"].split(), gold_tier=it["tier"],
                       mid=len(it["pause_after"].split()) - 1)
        elif k == "simple":
            yield dict(item_id=it["item_id"], role="simple", hist=hist, words=it["request"].split(), gold_tier=it["tier"])


def interruptions(items):
    for it in items:
        if it["kind"] == "bargein":
            for x in it["interruptions"]:
                yield dict(item_id=it["item_id"], hist=[("user", it["request"])], reply=it["reply"], cut_at=it["cut_at"],
                           text=x["text"], gold=x["label"])


def make_controller(name, split):
    if name == "silence":
        return SilenceController(0.7)
    if name in ("rebut", "rebut_v1", "rebut_v3", "rebut_v4", "rebut_v5", "rebut_v6", "rebut_v7", "rebut_v8", "rebut_v9", "rebut_v10"):
        # v1 (11-15 first try): one end-of-turn check at 0.8 s -> early replies; rebut = two-stage (0.8 strict, 1.6);
        # v3 = rebuts one-sided claims too, long pause 1.2 s (rebutted 7/8 opinions but in barrages, nitpicked facts);
        # v4 = v3 + no nitpicking + skip the next sentence check after an interjection
        from system.controllers import RebutController
        kw = {"rebut_v1": {"long_pause_s": None}, "rebut_v3": {"long_pause_s": 1.2, "check_style": "debate"},
              "rebut_v4": {"long_pause_s": 1.2, "check_style": "debate2", "skip_after_interject": 1},
              # v5 = v4 with long pause 1.4 s (synthetic sentence gaps reach 1.28 s) and greedy decisions
              "rebut_v5": {"long_pause_s": 1.4, "check_style": "debate2", "skip_after_interject": 1,
                           "decide_temperature": 0.0},
              # v6 = v5 + cancel a reply that has not started playing when the user resumes (F3/O6 replied after
              # the user's next sentence had begun: checks run until the next word + 0.3 s detection delay)
              "rebut_v6": {"long_pause_s": 1.4, "check_style": "debate2", "skip_after_interject": 1,
                           "decide_temperature": 0.0, "drop_if_resumed": True},
              # v7 = v6 + no strict (short-pause) turn end after a cut-in this turn: in v6 the user's next sentence
              # after an interjection read as a hand-over -> a full reply that was then yielded (3/28 items)
              "rebut_v7": {"long_pause_s": 1.4, "check_style": "debate2", "skip_after_interject": 1,
                           "decide_temperature": 0.0, "drop_if_resumed": True,
                           "no_strict_after_interject": True},
              # v8 = v7 + the LLM decides barge-in yield (Laya yielded on ~85% of FDB v1.5 backchannels/side talk)
              "rebut_v8": {"long_pause_s": 1.4, "check_style": "debate2", "skip_after_interject": 1,
                           "decide_temperature": 0.0, "drop_if_resumed": True,
                           "no_strict_after_interject": True, "yield_mode": "llm"},
              # v9 = v8 with YIELD_PROMPT_V2 (v8 talked through real barge-ins: "when unsure, CONTINUE" was too strong)
              "rebut_v9": {"long_pause_s": 1.4, "check_style": "debate2", "skip_after_interject": 1,
                           "decide_temperature": 0.0, "drop_if_resumed": True,
                           "no_strict_after_interject": True, "yield_mode": "llm", "yield_prompt": "v2"},
              # v10 = v9 + quick yield (user speech < 1.5 s into our reply = premature reply; v9 kept talking 2-3 words
              # over resumed users: pause TOR 0.15 vs v7 0.07) + overlap words we did not yield to are dropped (v9
              # ignored side talk but answered it after finishing: talking_to_other respond 0.51)
              "rebut_v10": {"long_pause_s": 1.4, "check_style": "debate2", "skip_after_interject": 1,
                            "decide_temperature": 0.0, "drop_if_resumed": True,
                            "no_strict_after_interject": True, "yield_mode": "llm", "yield_prompt": "v2",
                            "quick_yield_s": 1.5, "drop_ignored_overlap": True}}.get(name, {})
        return RebutController("convaiinnovations/laya", **kw)
    if name.startswith("rebut_laya"):
        # trained Laya decides at rebut_v10's decision points; the LLM only writes the words. Checkpoint:
        # runs/laya/<suffix or "distill_v1">, thresholds from its thresholds.json (tuned on the distill dev split)
        from system.controllers import RebutController
        ck = os.path.join(ROOT, "runs", "laya", name.split(":", 1)[1] if ":" in name else "distill_v1")
        th = os.path.join(ck, "thresholds.json")
        return RebutController(ck, long_pause_s=1.4, skip_after_interject=1, drop_if_resumed=True,
                               no_strict_after_interject=True, yield_mode="llm", quick_yield_s=1.5,
                               drop_ignored_overlap=True, decider="laya",
                               thresholds=json.load(open(th)) if os.path.exists(th) else None)
    if name.startswith("rebut_qwen"):
        # bigger decision model: Qwen3-1.7B + LoRA runs/qwen_dec/<suffix> (default distill_e2/ep2), served by the
        # Tier-1 server as "dec" (run the tiers job with T1_EXTRA='--enable-lora ... --lora-modules dec=<abs path>')
        from system.controllers import RebutQwenController
        ck = os.path.join(ROOT, "runs", "qwen_dec", name.split(":", 1)[1] if ":" in name else "distill_e2/ep2")
        th = os.path.join(ck, "thresholds.json")
        return RebutQwenController(long_pause_s=1.4, skip_after_interject=1, drop_if_resumed=True,
                                   no_strict_after_interject=True, yield_mode="llm", quick_yield_s=1.5,
                                   drop_ignored_overlap=True,
                                   thresholds=json.load(open(th)) if os.path.exists(th) else None)
    if name == "laya0":
        return LayaController("convaiinnovations/laya")
    if name.startswith("laya:"):
        return LayaController(name.split(":", 1)[1])
    if name == "oracle":
        rows = [json.loads(l) for l in open(os.path.join(ROOT, "data", "splits", f"{split}.jsonl"))]
        return OracleController(rows)
    raise ValueError(name)


def pct(xs, q):
    xs = sorted(x for x in xs if x is not None)
    return round(xs[min(len(xs) - 1, int(q * len(xs)))], 3) if xs else None


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--controller", required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fake", action="store_true", help="fake tiers (offline check)")
    a = ap.parse_args()
    items = [json.loads(l) for l in open(os.path.join(ROOT, "data", "splits", f"{a.split}_items.jsonl"))]
    U, B = list(utterances(items)), list(interruptions(items))
    if a.limit:
        U, B = U[:a.limit], B[:a.limit]
    ctl = make_controller(a.controller, a.split)
    if a.fake:  # offline plumbing check, no servers
        from system.tiers import FakeTier
        tiers = {"t1": FakeTier("t1", ttft=0.05), "t2": FakeTier("t2", ttft=0.3)}
    else:
        tiers = {"t1": LLMTier("t1"), "t2": LLMTier("t2")}
    out_dir = os.path.join(ROOT, "runs", "synthetic")
    os.makedirs(out_dir, exist_ok=True)
    tag = a.controller.replace("laya:", "laya_").replace("/", "_")
    out_path = os.path.join(out_dir, f"{tag}_{a.split}.jsonl")
    sem = asyncio.Semaphore(a.concurrency)
    results = []

    async def one_u(u):
        async with sem:
            t0 = time.time()
            try:
                r = await run_user_turn(ctl, tiers, u["hist"], u["words"], mid_pause_after=u.get("mid"), canned=canned)
                o = r["outcome"]
                o["resp_kind"] = o.pop("kind", None)  # "answer" | "clarify"; "kind" is the record type below
            except Exception as e:  # keep going; count failures
                o = dict(error=repr(e)[:300])
            rec = {**{k: v for k, v in u.items() if k not in ("hist", "words")}, **o,
                   "kind": "utterance", "n_words": len(u["words"]), "wall_s": round(time.time() - t0, 2)}
            results.append(rec)

    async def one_b(b):
        async with sem:
            try:
                r = await run_bargein(ctl, b["hist"], b["reply"], b["cut_at"], b["text"])
                rec = dict(kind="bargein", item_id=b["item_id"], text=b["text"], gold=b["gold"], pred=r["action"],
                           stop_latency_s=r["stop_latency_s"], words_heard=r["words_heard"],
                           ctl_ms=[e["ms"] for e in r["log"]])
            except Exception as e:
                rec = dict(kind="bargein", item_id=b["item_id"], error=repr(e)[:300])
            results.append(rec)

    t0 = time.time()
    await asyncio.gather(*(one_u(u) for u in U), *(one_b(b) for b in B))
    with open(out_path, "w") as f:
        for r in results:
            f.write(json.dumps(r, default=str) + "\n")
    ut = [r for r in results if r["kind"] == "utterance" and "error" not in r]
    bi = [r for r in results if r["kind"] == "bargein" and "error" not in r]
    unamb = [r for r in ut if r["role"] != "ambiguous"]
    amb = [r for r in ut if r["role"] == "ambiguous"]
    answered = [r for r in ut if r.get("ttfr") is not None]
    summary = dict(
        controller=a.controller, split=a.split, n_utterances=len(ut), n_interruptions=len(bi),
        errors=sum("error" in r for r in results), wall_s=round(time.time() - t0, 1),
        ttfr_median=pct([r["ttfr"] for r in answered], 0.5), ttfr_p90=pct([r["ttfr"] for r in answered], 0.9),
        no_tier2_rate=round(sum(r.get("tier") != "t2" for r in ut) / max(1, len(ut)), 3),
        tier_mix={t: sum(r.get("tier") == t for r in ut) for t in ("t0", "t1", "t2")},
        false_cutin_endturn=round(sum(r["false_cutin"] for r in ut if r["role"] == "endturn") / max(1, sum(r["role"] == "endturn" for r in ut)), 3),
        interject_rate_ambiguous=round(sum(r["interject_at"] is not None for r in amb) / max(1, len(amb)), 3),
        interject_rate_unambiguous=round(sum(r["interject_at"] is not None for r in unamb) / max(1, len(unamb)), 3),
        interject_offset_words_median=pct([r["interject_at"] - r["earliest"] for r in amb if r["interject_at"] is not None], 0.5),
        fallback_rate=round(sum(r["fallback"] for r in ut) / max(1, len(ut)), 3),
        backchannels_per_utt=round(sum(r["n_backchannel"] for r in ut) / max(1, len(ut)), 3),
        ctl_ms_mean=round(statistics.mean([r["ctl_ms_mean"] for r in ut]), 1) if ut else None,
        ctl_ms_max=round(max([r["ctl_ms_max"] for r in ut] or [0]), 1),
        yield_acc=round(sum(r["pred"] == r["gold"] for r in bi) / max(1, len(bi)), 3),
        stop_latency_median=pct([r["stop_latency_s"] for r in bi if r["pred"] == "yield"], 0.5),
    )
    print("SUMMARY " + json.dumps(summary))
    json.dump(summary, open(out_path.replace(".jsonl", "_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    asyncio.run(main())
