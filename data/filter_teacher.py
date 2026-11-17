"""Filter the 27B teacher's labels: drop every row where the teacher contradicts what we know by construction
(user 11-17: "not training on wrong behaviour from the teacher"). Rows are dropped, never relabelled.

  rebut      correct items (math_ok, fact_ok, neutral, raw_*: no mistake exists)  -> drop "cut in"
             error items (fact_err, math_err, math_err_mix): the mistake sentence e is located offline (stage 1)
               sentence j < e        -> drop "cut in" (too early: nothing wrong has been said yet)
               j == e or j == e + 1  -> drop "wait"   (the teacher misses the mistake)
               j > e + 1             -> keep          (no ground truth that late)
             opinion                 -> keep (debatable by design)
  addressed  side / background / backchannel -> drop "yield";  interrupt -> drop "continue";  goon / next -> keep
  done       raw_endturn mid-thought pause (partial == pause_after)  -> drop "user is done"
  AMI rows   human labels, kept.

Stage 1 (needs the 27B; run inside slurm/serve_tiers.sbatch): for each error item the 27B sees the numbered spoken
sentences (+ the GSM8K problem and reference solution for math_err_mix, re-derived from the item's seed), is told
exactly one sentence makes the mistake, reasons, and answers "ANSWER: <n>". 3 samples (temperature 0.7); the item is
kept only if at least 2 agree, else all its rebut rows are dropped.  Cache: data/distill/error_idx.jsonl.
Stage 2: data/distill/{train,dev}_all_v2.jsonl -> {train,dev}_all_v2f.jsonl + _stats_v2f.json.

python data/filter_teacher.py [--rows-only] [--concurrency 48]
"""
import argparse, asyncio, collections, json, os, random, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "data", "distill")
SENT = re.compile(r"(?<=[.!?])\s+")
ERR_KINDS = ("fact_err", "math_err", "math_err_mix")
OK_KINDS = ("fact_ok", "math_ok", "neutral", "raw_simple", "raw_endturn", "raw_ambiguous")
LOCATE = ("Below is what a person said aloud, one numbered sentence at a time. Exactly one sentence contains {what}. "
          "{extra}Go through the sentences one by one and check each, then end with one line exactly in the form "
          "ANSWER: <number of the first sentence that contains the mistake>.\n\n{ref}{numbered}")
WHAT = {"fact_err": ("a factual error or common misconception stated as true", ""),
        "math_err": ("a mistake in the math (a calculation or reasoning step)",
                     "Later sentences may carry the wrong number forward; give the sentence where it is first made. "),
        "math_err_mix": ("a mistake in the math (a calculation or reasoning step)",
                         "Later sentences may carry the wrong number forward; give the sentence where it is first made. ")}


def jl(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def sentences(text):
    return [s for s in SENT.split(text) if s.strip()]


def gsm_reference(iid, gsm):
    """Re-derive the GSM8K TRAIN example of a math_err_mix item (data/gen_distill.py: rng = Random(iid);
    n = rng.randint(5, 10); ex = gsm[rng.randrange(len(gsm))])."""
    rng = random.Random(iid)
    rng.randint(5, 10)
    ex = gsm[rng.randrange(len(gsm))]
    return ex["question"], re.sub(r"<<[^>]*>>", "", ex["answer"])


async def locate_all(items, conc):
    from bench.audio_sim import _llm_text
    from system.tiers import LLMTier
    from datasets import load_dataset
    gsm = load_dataset("openai/gsm8k", "main", split="train")
    t2, sem = LLMTier("t2"), asyncio.Semaphore(conc)
    path = os.path.join(OUT, "error_idx.jsonl")
    done = {r["item_id"] for r in jl(path)}
    todo = [it for it in items if it["kind"] in ERR_KINDS and it["item_id"] not in done]
    print(f"locating mistakes in {len(todo)} items ({len(done)} cached)", flush=True)

    async def one(it):
        ss = sentences(it["text"])
        what, extra = WHAT[it["kind"]]
        ref = ""
        if it["kind"] == "math_err_mix":
            q, a = gsm_reference(it["item_id"], gsm)
            ref = f"The problem: {q}\nA correct reference solution: {a}\n\nWhat the person said:\n"
        prompt = LOCATE.format(what=what, extra=extra, ref=ref,
                               numbered="\n".join(f"{k + 1}. {s}" for k, s in enumerate(ss)))
        votes = []
        for _ in range(3):
            async with sem:
                txt, _ = await _llm_text(t2, [], prompt, max_tokens=900, temperature=0.7)
            m = re.findall(r"ANSWER:\s*\**\s*(\d+)", txt or "")
            votes.append(int(m[-1]) - 1 if m and 1 <= int(m[-1]) <= len(ss) else None)
        c = collections.Counter(v for v in votes if v is not None)
        e = c.most_common(1)[0][0] if c and c.most_common(1)[0][1] >= 2 else None
        with open(path, "a") as f:
            f.write(json.dumps({"item_id": it["item_id"], "kind": it["kind"], "votes": votes, "e": e,
                                "n_sent": len(ss)}) + "\n")

    for i in range(0, len(todo), 200):
        await asyncio.gather(*(one(it) for it in todo[i:i + 200]))
        print(f"  {min(i + 200, len(todo))}/{len(todo)}", flush=True)


def last_line(state):
    return state.rsplit("\n", 1)[-1]


def keep_row(r, items, err_idx, pause_after):
    """-> (keep, reason)"""
    m = r["meta"]
    if m.get("source") != "llm":
        return True, "human"
    q, kind = m["q"], m["kind"]
    y = r["expected"][q]
    if q == "addressed":
        ok = m.get("overlap_kind")
        if ok in ("side", "background", "backchannel"):
            return (not y), f"addressed/{ok}"
        if ok == "interrupt":
            return y, "addressed/interrupt"
        return True, f"addressed/{ok}"
    if q == "done":
        pa = pause_after.get(m["item_id"])
        if pa is not None and last_line(r["state"]).split("pause): ", 1)[-1] == pa:
            return (not y), "done/midthought"
        return True, "done/other"
    # rebut
    if kind in OK_KINDS:
        return (not y), "rebut/correct_item"
    if kind not in ERR_KINDS:
        return True, f"rebut/{kind}"
    e = err_idx.get(m["item_id"])
    if e is None:
        return False, "rebut/error_unlocated"
    partial = last_line(r["state"]).split("(in progress): ", 1)[-1]
    ss = items[m["item_id"]]
    cands = [k for k, s in enumerate(ss) if s == sentences(partial)[-1]]
    if len(cands) != 1:
        return False, "rebut/sentence_unmatched"
    j = cands[0]
    if j < e:
        return (not y), "rebut/before_error"
    if j <= e + 1:
        return y, "rebut/at_error"
    return True, "rebut/after_error"


def filter_rows():
    items = {it["item_id"]: sentences(it["text"]) for it in jl(os.path.join(OUT, "gen.jsonl"))}
    err_idx = {r["item_id"]: r["e"] for r in jl(os.path.join(OUT, "error_idx.jsonl"))}
    pause_after = {f"raw-endturn-{k:04d}": r["pause_after"]
                   for k, r in enumerate(jl(os.path.join(ROOT, "data", "raw", "endturn.jsonl"))) if r.get("pause_after")}
    stats = {}
    for sp in ("train", "dev"):
        kept, st = [], collections.defaultdict(lambda: [0, 0])
        for r in jl(os.path.join(OUT, f"{sp}_all_v2.jsonl")):
            k, why = keep_row(r, items, err_idx, pause_after)
            st[why][0] += 1; st[why][1] += k
            if k:
                kept.append(r)
        with open(os.path.join(OUT, f"{sp}_all_v2f.jsonl"), "w") as f:
            for r in kept:
                f.write(json.dumps(r) + "\n")
        stats[sp] = {w: {"rows": v[0], "kept": v[1]} for w, v in sorted(st.items())}
        print(sp, len(kept), json.dumps(stats[sp]), flush=True)
    json.dump(stats, open(os.path.join(OUT, "_stats_v2f.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows-only", action="store_true")
    ap.add_argument("--concurrency", type=int, default=48)
    a = ap.parse_args()
    if not a.rows_only:
        asyncio.run(locate_all(jl(os.path.join(OUT, "gen.jsonl")), a.concurrency))
    filter_rows()


if __name__ == "__main__":
    main()
