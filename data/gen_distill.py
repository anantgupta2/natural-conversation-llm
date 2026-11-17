"""Training rows for the trained Laya controller (rebut_laya), distilled from rebut_v10's LLM decisions.

The 27B LLM labels decision points with rebut_v10's EXACT prompts and parsing (imported from bench/audio_sim, greedy),
on conversations that share nothing with the test benchmarks (FDB, MIB; MIB is built from GSM8K TEST, the math
monologues here come from GSM8K TRAIN). Laya learns one yes/no question per decision point:
  Q_REBUT     at a sentence end while the user speaks   <- CHECK_PROMPT_DEBATE2 (INTERRUPT / PASS)
  Q_DONE      at a pause, "short" (~0.8 s) and "long" (~1.4 s)
                                                         <- TURN_PROMPT_STRICT (short; TURN_PROMPT after a question)
                                                            and TURN_PROMPT (long)   (REPLY / WAIT)
  Q_ADDRESSED when speech overlaps the assistant          <- YIELD_PROMPT_V2 (YIELD / CONTINUE)

Stages, each cached under data/distill/ (a rerun skips finished work, so a killed job resumes):
  1. gen.jsonl       the LLM writes user monologues: 6 kinds x --n-per-kind, 4-7 spoken sentences each; plus the
                     user requests of data/raw (simple, endturn, ambiguous) as short items.
  2. labels.jsonl    each item is walked sentence by sentence as bench/audio_sim does: Q_REBUT at every sentence end
                     (on INTERRUPT the interjection joins the history and the partial restarts, v10's skip-one-check
                     and no-strict-after-interjection rules apply), Q_DONE short+long at every sentence end (and at the
                     endturn items' mid-sentence pause). Then overlap contexts: the assistant's reply (the long-stage
                     REPLY at the last sentence) or interjection, cut at a random word; overlapping speech of 5 kinds
                     (LLM-written side talk / background / interruption / user going on, plus fixed backchannels),
                     labelled at word prefixes 1, 2, 3, 5 and all.
  3. train.jsonl / dev.jsonl   {state, questions, expected, meta}; split by item (15% dev, seed 0).
Usage (inside slurm/serve_tiers.sbatch, which serves t2 and exports CONVAI_T2_URL):
  python data/gen_distill.py [--n-per-kind 150] [--concurrency 48]
"""
import argparse, asyncio, hashlib, json, os, random, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bench.audio_sim import (CHECK_MAX_TOKENS, CHECK_PROMPTS, TURN_PROMPT, TURN_PROMPT_STRICT,  # noqa: E402
                             _llm_decide, _llm_text, _yield_decide, YIELD_PROMPT_V2)
from controller.laya_questions import Q_DONE, Q_REBUT, state_text  # noqa: E402
from system.controllers import Q_ADDRESSED  # noqa: E402

OUT = os.path.join(ROOT, "data", "distill")
MAX_HIST = 4  # LayaController.max_history_turns
TEMP = 0.0    # rebut_v10 decide_temperature
BACKCHANNELS = ["mm-hmm", "yeah", "okay", "right", "uh-huh", "totally", "yeah okay", "oh wow", "I see", "mhm yeah",
                "sure", "yes yes"]
TOPICS = ["the human body", "space and planets", "climate and weather", "cooking", "personal finance", "history",
          "animals", "sleep", "exercise", "nutrition", "electric cars", "smartphones", "social media", "remote work",
          "education", "music", "movies", "travel", "languages", "economics", "chemistry", "physics", "geography",
          "the ocean", "gardening", "pets", "video games", "sports", "medicine", "vaccines", "coffee and tea",
          "renewable energy", "programming", "artificial intelligence", "housing", "cities", "public transport",
          "art", "books", "photography", "parenting", "relationships", "mental health", "productivity", "fashion",
          "board games", "cars", "airplanes", "the internet", "dinosaurs", "volcanoes", "the moon", "insects",
          "birds", "rivers and lakes", "ancient Egypt", "the Roman Empire", "world wars", "elections", "taxes"]
SPOKEN = ("Write only what a person says aloud to a voice assistant in one go: {n} spoken sentences, first person, "
          "conversational, no lists, no quotation marks, no stage directions. ")
KINDS = {
    "fact_err": SPOKEN + "Topic: {topic}. Exactly one sentence (not the first) states a common misconception or a "
                         "factual error as if it were true; every other sentence is correct.",
    "fact_ok": SPOKEN + "Topic: {topic}. Share some facts you find interesting; every statement is correct.",
    "opinion": SPOKEN + "Topic: {topic}. Argue a one-sided, debatable opinion as if it were obvious.",
    "neutral": SPOKEN + "Topic: {topic}. Tell a short personal story or describe your plans, then ask for help or an "
                        "opinion at the end. Nothing anyone could call a factual mistake.",
    "math_err": ("Here is a grade-school math problem and its correct solution. Write only what a student says aloud "
                 "while explaining the solution step by step, in {n} spoken sentences, starting with the question. "
                 "Make exactly one calculation mistake in a middle step and carry the wrong number through to the end, "
                 "without pointing it out.\nProblem: {q}\nSolution: {a}"),
    # 11-17 enrichment (cut-in rows were 6% of the data; MIB errors are mostly reasoning slips, not arithmetic)
    "math_err_mix": ("Here is a grade-school math problem and its correct solution. Write only what a student says "
                     "aloud while explaining a solution step by step, in {n} spoken sentences, starting with the "
                     "question. Make exactly one mistake of this kind in a middle step: {etype}. Carry its consequence "
                     "through to the end, without pointing it out.\nProblem: {q}\nSolution: {a}"),
    "math_ok": ("Here is a grade-school math problem and its correct solution. Write only what a student says aloud "
                "while explaining the solution step by step, in {n} spoken sentences, starting with the question. "
                "Every step is correct.\nProblem: {q}\nSolution: {a}"),
}
ERROR_TYPES = ["an arithmetic slip (a wrong sum, product or difference)",
               "a misread quantity (use a different number than the problem gives)",
               "a wrong operation (e.g. add where you should multiply or subtract)",
               "a forgotten part of the problem (leave out one item, person, day or condition)",
               "a wrong unit or rate conversion (e.g. minutes vs hours, per day vs per week)",
               "a misunderstood relation (e.g. 'twice as many' or 'less than' applied the wrong way)"]
OVERLAP_PROMPT = ("The assistant in this conversation is speaking: \"{reply}\"\nWrite four lines in exactly this "
                  "format, each a short spoken sentence:\nSIDE: something the user says to another person in the room, "
                  "starting with that person's name or 'hey'\nBACKGROUND: a remark by someone else in the room, "
                  "unrelated to the conversation\nINTERRUPT: the user cutting in on the assistant with a question, "
                  "objection, correction or change of topic\nGOON: the user talking over the assistant to continue "
                  "their own previous point")
SENT = re.compile(r"(?<=[.!?])\s+")


def jl(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def append(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def split_of(item_id):
    return "dev" if int(hashlib.md5(item_id.encode()).hexdigest(), 16) % 100 < 15 else "train"


def clean(text):
    text = text.strip().strip('"').strip()
    return re.sub(r"\s+", " ", text)


# ------------------------------------------------------------------------------------------------ stage 1
async def generate(t2, n_per_kind, sem, rng, counts=None):
    path = os.path.join(OUT, "gen.jsonl")
    done = {r["item_id"] for r in jl(path)}
    from datasets import load_dataset
    gsm = load_dataset("openai/gsm8k", "main", split="train")  # TRAIN split; MIB uses GSM8K test
    jobs = []
    for kind in KINDS:
        for k in range((counts or {}).get(kind, n_per_kind)):
            iid = f"{kind}-{k:04d}"
            if iid in done:
                continue
            fresh = k >= 150 or kind == "math_err_mix"  # 11-17 enrichment items
            if fresh:  # own seed per item; math solutions run longer, like MIB's
                rng = random.Random(iid)
            n = rng.randint(5, 10) if kind.startswith("math") and fresh else rng.randint(4, 7)
            if kind.startswith("math"):
                ex = gsm[rng.randrange(len(gsm))]
                prompt = KINDS[kind].format(n=n, q=ex["question"], a=re.sub(r"<<[^>]*>>", "", ex["answer"]),
                                            etype=ERROR_TYPES[k % len(ERROR_TYPES)])
            else:
                prompt = KINDS[kind].format(n=n, topic=rng.choice(TOPICS))
            jobs.append((iid, kind, prompt))

    async def one(iid, kind, prompt):
        async with sem:
            text, _ = await _llm_text(t2, [], prompt, max_tokens=400, temperature=0.9)
        text = clean(text)
        if len(SENT.split(text)) >= 2:
            append(path, {"item_id": iid, "kind": kind, "history": [], "text": text})

    await asyncio.gather(*(one(*j) for j in jobs))
    items = jl(path)
    # short user requests already generated for the earlier controller (data/raw, 11-14): broaden Q_DONE/Q_REBUT
    for name in ("simple", "endturn", "ambiguous"):
        for k, r in enumerate(jl(os.path.join(ROOT, "data", "raw", f"{name}.jsonl"))):
            hist = r.get("history") or []
            hist = [(h["speaker"], h["text"]) if isinstance(h, dict) else tuple(h) for h in hist]
            items.append({"item_id": f"raw-{name}-{k:04d}", "kind": f"raw_{name}", "history": hist,
                          "text": clean(r["request"]), "pause_after": r.get("pause_after")})
    return items


# ------------------------------------------------------------------------------------------------ stage 2
async def label_item(t2, it, sem, rng, rebut_only=False):
    """Walk one item like bench/audio_sim; returns label records (dicts with q, history, partial, ...).
    rebut_only (11-17 enrichment): only Q_REBUT along the same walk (no Q_DONE, no overlap contexts)."""
    out = []
    history = [tuple(h) for h in it["history"]]
    sents = [s for s in SENT.split(it["text"]) if s.strip()]
    partial, skip, interjected, reply = "", 0, False, None

    async def decide(prompt, tag, part, hist, max_tokens):
        async with sem:
            return await _llm_decide(t2, hist, part, prompt, tag, max_tokens=max_tokens, temperature=TEMP)

    # mid-sentence pause of the endturn items (the user stops mid-thought)
    if it.get("pause_after"):
        for stage, prompt in (("short", TURN_PROMPT_STRICT), ("long", TURN_PROMPT)):
            r, _ = await decide(prompt, "REPLY:", it["pause_after"], history, 150)
            out.append(dict(q="done", stage=stage, history=list(history), partial=it["pause_after"], y=r is not None))
    for k, s in enumerate(sents):
        partial = (partial + " " + s).strip()
        last = k == len(sents) - 1
        # Q_REBUT at every sentence end, the last one too: at runtime nobody knows yet that the user will stop
        if skip > 0:
            skip -= 1
        else:
            r, _ = await decide(CHECK_PROMPTS["debate2"], "INTERRUPT:", partial, history, CHECK_MAX_TOKENS)
            out.append(dict(q="rebut", history=list(history), partial=partial, y=r is not None))
            if r is not None:
                out.append(dict(q="_interjection", history=list(history), partial=partial, text=r,
                                next=None if last else sents[k + 1]))
                history += [("user", partial), ("assistant", r)]
                partial, skip, interjected = "", 1, True
                continue
        if rebut_only:
            continue
        stages = [("short", TURN_PROMPT if partial.endswith("?") else TURN_PROMPT_STRICT), ("long", TURN_PROMPT)]
        for stage, prompt in stages:
            if stage == "short" and interjected:  # v10: no strict turn end after a cut-in this turn
                continue
            r, _ = await decide(prompt, "REPLY:", partial, history, 150)
            out.append(dict(q="done", stage=stage, history=list(history), partial=partial, y=r is not None))
            if last and stage == "long":
                reply = r
    if rebut_only:
        return [r for r in out if not r["q"].startswith("_")]
    contexts = []
    if partial:  # the turn did not end on an interjection: the assistant answers it
        if reply is None:  # the LLM never replied at the end: write the reply it would give
            async with sem:
                reply, _ = await _llm_text(t2, history, partial, max_tokens=150, temperature=TEMP)
        contexts.append((history + [("user", partial)], reply, None))
    contexts += [(r["history"] + [("user", r["partial"])], r["text"], r["next"]) for r in out if r["q"] == "_interjection"]
    for hist_now, said, user_next in contexts:
        words = said.split()
        if len(words) < 6:
            continue
        cut = rng.randint(3, len(words) - 3)
        spoken = " ".join(words[:cut])
        async with sem:
            gen, _ = await _llm_text(t2, [], OVERLAP_PROMPT.format(reply=said), max_tokens=200, temperature=0.9)
        overl = {m.group(1).lower(): clean(m.group(2)) for m in re.finditer(r"^(SIDE|BACKGROUND|INTERRUPT|GOON):\s*(.+)$",
                                                                             gen, re.M)}
        if user_next:
            overl["next_sentence"] = user_next  # the user simply goes on over our interjection (debate / MIB)
        for b in rng.sample(BACKCHANNELS, 2):
            overl.setdefault("backchannel_" + b, b)
        for kind, text in overl.items():
            ws = text.split()
            for n in sorted({1, 2, 3, 5, len(ws)}):
                if n > len(ws):
                    continue
                over = " ".join(ws[:n])
                async with sem:  # v10 gives the LLM the history incl. the reply being spoken, plus the spoken part
                    stop, _ = await _yield_decide(t2, hist_now + [("assistant", said)], spoken, over,
                                                  temperature=TEMP, prompt=YIELD_PROMPT_V2)
                out.append(dict(q="addressed", history=hist_now, spoken=spoken, partial=over, y=stop,
                                overlap_kind=kind.split("_")[0], n_words=n))
    return [r for r in out if not r["q"].startswith("_")]


async def label_all(t2, items, sem, rng, rebut_only=False):
    path = os.path.join(OUT, "labels.jsonl")
    done = {r["item_id"] for r in jl(path)}

    async def one(it):
        if it["item_id"] in done:
            return
        try:
            recs = await label_item(t2, it, sem, random.Random(it["item_id"]), rebut_only)
        except Exception as e:  # one bad item must not kill the job
            print("label error", it["item_id"], repr(e)[:200], flush=True)
            return
        append(path, {"item_id": it["item_id"], "kind": it["kind"], "labels": recs})

    todo = [it for it in items if it["item_id"] not in done]
    print(f"labelling {len(todo)} items ({len(done)} done)", flush=True)
    for i in range(0, len(todo), 200):  # batches, so progress shows in the log
        await asyncio.gather(*(one(it) for it in todo[i:i + 200]))
        print(f"  {min(i + 200, len(todo))}/{len(todo)}", flush=True)


# ------------------------------------------------------------------------------------------------ stage 3
QUESTIONS = {"rebut": Q_REBUT, "done": Q_DONE, "addressed": Q_ADDRESSED}


def to_rows(cap_addressed=None, exclude_from=None, suffix=""):
    """cap_addressed: {"train": n, "dev": n} -- overlap rows outnumber the others ~10:1 (5 overlap kinds x up to 5
    word prefixes per context); a random sample of them is kept (seed 0), every other row is kept.
    exclude_from: row files whose items are skipped (11-17: only the enrichment items -> train<suffix>.jsonl)."""
    rows = {"train": [], "dev": []}
    skip_items = {r["meta"]["item_id"] for f in (exclude_from or []) for r in jl(f)}
    for rec in jl(os.path.join(OUT, "labels.jsonl")):
        if rec["item_id"] in skip_items:
            continue
        sp = split_of(rec["item_id"])
        for k, l in enumerate(rec["labels"]):
            hist = [tuple(h) for h in l["history"]][-MAX_HIST:]
            if l["q"] == "addressed":
                st = state_text(hist, l["partial"], floor="system", system_partial=l["spoken"])
            else:
                st = state_text(hist, l["partial"], pause=l.get("stage"))
            meta = {"role": "distill", "source": "llm", "item_id": rec["item_id"], "kind": rec["kind"], "q": l["q"],
                    **{m: l[m] for m in ("stage", "overlap_kind", "n_words") if m in l}}
            rows[sp].append({"state": st, "questions": {l["q"]: QUESTIONS[l["q"]]}, "expected": {l["q"]: bool(l["y"])},
                             "meta": meta})
    rng = random.Random(0)
    for sp in rows:
        cap = (cap_addressed or {}).get(sp)
        ad = [r for r in rows[sp] if r["meta"]["q"] == "addressed"]
        if cap and len(ad) > cap:
            keep = set(map(id, rng.sample(ad, cap)))
            rows[sp] = [r for r in rows[sp] if r["meta"]["q"] != "addressed" or id(r) in keep]
        rng.shuffle(rows[sp])
    stats = {}
    for sp, rs in rows.items():
        with open(os.path.join(OUT, f"{sp}{suffix}.jsonl"), "w") as f:
            for r in rs:
                f.write(json.dumps(r) + "\n")
        st = {}
        for r in rs:
            key = r["meta"]["q"] + ("/" + r["meta"]["stage"] if "stage" in r["meta"] else "")
            c = st.setdefault(key, [0, 0])
            c[0] += 1; c[1] += r["expected"][r["meta"]["q"]]
        stats[sp] = {k: {"rows": v[0], "true": v[1]} for k, v in sorted(st.items())}
        print(sp, len(rs), json.dumps(stats[sp]), flush=True)
    json.dump(stats, open(os.path.join(OUT, f"_stats{suffix}.json"), "w"), indent=1)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-kind", type=int, default=150)
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--rows-only", action="store_true")
    ap.add_argument("--cap-addressed-train", type=int, default=20000)
    ap.add_argument("--cap-addressed-dev", type=int, default=4000)
    ap.add_argument("--counts", default="", help="per-kind item counts, e.g. math_err_mix=1200,math_ok=750")
    ap.add_argument("--rebut-only", action="store_true", help="label only Q_REBUT for items not labelled yet")
    ap.add_argument("--new-rows", action="store_true",
                    help="rows only for items not in train_all_v1/dev_all_v1 -> train_new.jsonl / dev_new.jsonl")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if not a.rows_only:
        from system.tiers import LLMTier
        t2, sem, rng = LLMTier("t2"), asyncio.Semaphore(a.concurrency), random.Random(0)
        counts = {k: int(v) for k, v in (x.split("=") for x in a.counts.split(",") if x)}
        items = await generate(t2, a.n_per_kind, sem, rng, counts)
        print(f"{len(items)} items", flush=True)
        await label_all(t2, items, sem, rng, a.rebut_only)
    if a.new_rows:
        to_rows(None, [os.path.join(OUT, "train_all_v1.jsonl"), os.path.join(OUT, "dev_all_v1.jsonl")], "_new")
    else:
        to_rows({"train": a.cap_addressed_train, "dev": a.cap_addressed_dev})


if __name__ == "__main__":
    asyncio.run(main())
