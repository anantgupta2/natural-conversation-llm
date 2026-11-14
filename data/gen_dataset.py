"""Phase 1: generate the raw synthetic dataset with a self-hosted LLM (Qwen3.8-27B behind vLLM).

Four item kinds, written to data/raw/<kind>.jsonl (one JSON object per line, validated):
  ambiguous  : an ambiguous request + its matched unambiguous control (only the ambiguity differs)
  simple     : greetings/thanks/acks (tier t0) and short simple requests (tier t1)
  endturn    : a spoken-style request with a mid-thought pause point (tests WAIT vs TAKE_TURN)
  bargein    : an assistant reply in progress + user interruptions labelled continue / yield

Usage: python data/gen_dataset.py --endpoint http://host:port/v1 [--scale 1.0] [--only ambiguous,...]
Resumable: each (kind, domain, subtype, batch) job is keyed; finished keys are skipped on rerun.
"""
import argparse, asyncio, hashlib, json, os, random, re, sys
from openai import AsyncOpenAI

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw")
MODEL = "qwen3.8-27b"

DOMAINS = {
    "data_analysis": "plotting, statistics, ML experiments, spreadsheets, datasets",
    "travel": "flights, hotels, trains, rental cars, itineraries",
    "messaging": "emails, texts, Slack messages to colleagues, friends and family",
    "calendar": "meetings, reminders, events, rescheduling",
    "coding": "writing, fixing and explaining code, shell commands, git",
    "shopping": "ordering products, comparing items, returns, groceries",
    "documents": "summarizing, editing, translating and formatting documents and reports",
    "smart_home": "lights, thermostat, music, timers, appliances in different rooms",
}
HELDOUT_DOMAINS = {"smart_home"}  # whole domain kept out of train/dev for the held-out slice

AMBIG_TYPES = {
    "missing_parameter": "a required parameter is missing and has several plausible values "
                         "(e.g. 'book a flight to Portland' -- Oregon or Maine? 'plot the accuracy' -- which run?)",
    "ambiguous_referent": "a pronoun or noun phrase could refer to two or more things mentioned in the prior "
                          "dialogue (e.g. history mentions Sam and Alex, request says 'send it to him')",
    "underspecified_scope": "the scope or extent is unclear in a way that changes the answer "
                            "(e.g. 'summarize the report' when there are two reports, 'delete the old files' -- how old?)",
}

SYS = ("You write realistic, varied test data for a conversational assistant. Output ONLY a JSON array, "
       "no prose, no markdown fences. Vary wording, length, names and tone; avoid repeating templates.")

AMBIG_PROMPT = """Domain: {domain} ({ddesc}).
Ambiguity type: {atype} -- {adesc}.
Sub-focus for variety: {focus}.

Write {n} items. Each item is a JSON object with these keys:
- "history": list of 0-4 earlier turns as {{"speaker": "user"|"assistant", "text": str}}. Needed for referents; may be empty otherwise.
- "request": the user's ambiguous request, 8-30 words, natural spoken style. The ambiguity must be REAL: a careful human assistant would need to ask.
- "ambiguity_span": the exact substring of "request" that creates the ambiguity (copy it character for character).
- "readings": 2-3 distinct plausible interpretations.
- "intended": which reading the user actually means (copy one of "readings").
- "clarifying_question": the short question a good assistant would ask.
- "control": the SAME request rewritten minimally so that it is unambiguous and matches "intended" (same history). Change only what resolves the ambiguity.
- "tier": "t1" if a short answer suffices once clarified, "t2" if it needs reasoning or long output.
Output a JSON array of {n} objects."""

SIMPLE_PROMPT = """Write {n} varied user utterances to a voice/chat assistant of this kind: {kind}.
Context for variety: {focus}.
Each item: {{"history": list of 0-2 earlier turns as {{"speaker","text"}}, "request": str, "tier": "{tier}"}}.
Output a JSON array of {n} objects."""
SIMPLE_KINDS = {
    "t0": ["greetings ('hey there', 'good morning')", "thanks and acknowledgments after an assistant answer ('perfect, thanks', 'got it')",
           "goodbyes and small social phrases ('that's all for now', 'you're the best')"],
    "t1": ["short factual questions with one clear answer", "simple conversions or quick arithmetic",
           "a short yes/no or one-line follow-up about the previous assistant answer", "simple, fully specified one-step commands"],
}

ENDTURN_PROMPT = """Domain: {domain} ({ddesc}). Sub-focus: {focus}.
People speaking to a voice assistant pause mid-thought ("I need a flight to... um..."). Write {n} items:
- "request": a complete, unambiguous spoken request, 12-35 words, with natural fillers.
- "pause_after": the exact substring of "request" (a prefix ending at a word boundary) after which the speaker pauses mid-thought, BEFORE the request is complete. It must end where an assistant replying would clearly be cutting the user off (e.g. after "to", "and", "um", "the").
- "tier": "t1" or "t2".
Output a JSON array of {n} objects."""

BARGEIN_PROMPT = """Domain: {domain} ({ddesc}). Sub-focus: {focus}.
The assistant is in the middle of a spoken reply and the user says something. Write {n} items:
- "request": the user's original request.
- "reply": the assistant's full reply, 30-80 words.
- "cut_at": exact prefix of "reply" (word boundary) where the user starts talking.
- "interruptions": 4 objects {{"text": str, "label": "continue"|"yield", "kind": str}} for that same moment:
  two "continue" (backchannels/agreement: "mhm", "right, ok", "yeah go on") and two "yield"
  (pick from: correction of a detail, change of request, "stop"/"wait", an urgent question). Make yields and
  continues sometimes lexically close ("ok wait" vs "ok great").
Output a JSON array of {n} objects."""

FOCI = ["work context", "personal life", "a beginner user", "an expert user in a hurry", "a polite elderly user",
        "a terse user", "a multi-step task", "follow-up after an earlier answer"]


def jobs(scale):
    J = []
    for d, dd in DOMAINS.items():
        for a, ad in AMBIG_TYPES.items():
            for b in range(max(1, round(5 * scale))):            # 8*3*5 batches x 5 = 600 raw ambiguous pairs
                J.append(("ambiguous", d, a, b, AMBIG_PROMPT.format(domain=d, ddesc=dd, atype=a, adesc=ad, focus=FOCI[b % len(FOCI)], n=5)))
        for b in range(max(1, round(4 * scale))):                 # 8*4 x 6 = 192 endturn
            J.append(("endturn", d, "-", b, ENDTURN_PROMPT.format(domain=d, ddesc=dd, focus=FOCI[(b + 3) % len(FOCI)], n=6)))
        for b in range(max(1, round(3 * scale))):                 # 8*3 x 5 items x 4 = 480 interruptions
            J.append(("bargein", d, "-", b, BARGEIN_PROMPT.format(domain=d, ddesc=dd, focus=FOCI[(b + 5) % len(FOCI)], n=5)))
    for tier, kinds in SIMPLE_KINDS.items():
        for k in kinds:
            for b in range(max(1, round(4 * scale))):             # (3+4)*4 x 8 = 224 simple
                J.append(("simple", "-", f"{tier}:{k[:20]}", b, SIMPLE_PROMPT.format(n=8, kind=k, focus=FOCI[b % len(FOCI)], tier=tier)))
    return J


def key(j):
    return hashlib.md5("|".join(map(str, j[:4])).encode()).hexdigest()[:12]


def parse_array(text):
    text = re.sub(r"^```(json)?|```$", "", text.strip(), flags=re.M).strip()
    i, k = text.find("["), text.rfind("]")
    return json.loads(text[i:k + 1]) if i >= 0 and k > i else []


def norm_hist(h):
    return [{"speaker": t["speaker"], "text": t["text"]} for t in (h or []) if isinstance(t, dict) and t.get("speaker") in ("user", "assistant") and t.get("text")]


def validate(kind, it):
    """Return a cleaned item or None. Rules are strict on purpose: bad spans silently break labels later."""
    try:
        if kind == "ambiguous":
            r, sp, c = it["request"].strip(), it["ambiguity_span"].strip(), it["control"].strip()
            if not sp or sp not in r or r == c or it["intended"] not in it["readings"] or it.get("tier") not in ("t1", "t2"):
                return None
            return dict(history=norm_hist(it.get("history")), request=r, ambiguity_span=sp, readings=it["readings"],
                        intended=it["intended"], clarifying_question=it["clarifying_question"].strip(), control=c, tier=it["tier"])
        if kind == "simple":
            if not it["request"].strip() or it.get("tier") not in ("t0", "t1"):
                return None
            return dict(history=norm_hist(it.get("history")), request=it["request"].strip(), tier=it["tier"])
        if kind == "endturn":
            r, p = it["request"].strip(), it["pause_after"].strip()
            if not p or not r.startswith(p) or len(p.split()) >= len(r.split()) - 1 or it.get("tier") not in ("t1", "t2"):
                return None
            return dict(request=r, pause_after=p, tier=it["tier"])
        if kind == "bargein":
            rep, cut = it["reply"].strip(), it["cut_at"].strip()
            ints = [x for x in it["interruptions"] if x.get("label") in ("continue", "yield") and x.get("text", "").strip()]
            if not cut or not rep.startswith(cut) or cut == rep or len(ints) < 2:
                return None
            return dict(request=it["request"].strip(), reply=rep, cut_at=cut, interruptions=ints)
    except (KeyError, TypeError, AttributeError):
        return None


async def run_job(client, sem, j, out_f, done_f, stats, temp):
    kind, d, sub, b, prompt = j
    async with sem:
        for attempt in range(3):
            try:
                resp = await client.chat.completions.create(
                    model=MODEL, messages=[{"role": "system", "content": SYS}, {"role": "user", "content": prompt}],
                    temperature=temp, top_p=0.95, max_tokens=6000, seed=hash(key(j)) % (2 ** 31) + attempt,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}})
                items = parse_array(resp.choices[0].message.content)
                break
            except Exception as e:  # malformed JSON or transient server error
                stats["retry"] += 1
                items = []
        kept = 0
        for it in items:
            v = validate(kind, it) if isinstance(it, dict) else None
            if v is None:
                stats[f"{kind}_rejected"] += 1
                continue
            v.update(kind=kind, domain=d, subtype=sub, heldout=d in HELDOUT_DOMAINS, job=key(j))
            out_f[kind].write(json.dumps(v) + "\n"); kept += 1
        stats[f"{kind}_kept"] += kept
        for f in out_f.values():
            f.flush()
        done_f.write(key(j) + "\n"); done_f.flush()


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--only", default="ambiguous,simple,endturn,bargein")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--limit", type=int, default=0, help="run only the first N jobs (smoke)")
    ap.add_argument("--stats-file", default="")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    only = set(a.only.split(","))
    done_path = os.path.join(OUT, "_done_jobs.txt")
    done = set(open(done_path).read().split()) if os.path.exists(done_path) else set()
    J = [j for j in jobs(a.scale) if j[0] in only and key(j) not in done]
    if a.limit:  # interleave kinds so a pilot sees every kind
        by = {}
        for j in J:
            by.setdefault(j[0], []).append(j)
        J = [j for grp in zip(*by.values()) for j in grp][:a.limit] if len(by) > 1 else J[:a.limit]
    print(f"{len(J)} jobs to run ({len(done)} already done)", flush=True)
    out_f = {k: open(os.path.join(OUT, f"{k}.jsonl"), "a") for k in only}
    from collections import Counter
    stats = Counter()
    client = AsyncOpenAI(base_url=a.endpoint, api_key="EMPTY", timeout=900)
    sem = asyncio.Semaphore(a.concurrency)
    with open(done_path, "a") as done_f:
        await asyncio.gather(*(run_job(client, sem, j, out_f, done_f, stats, a.temperature) for j in J))
    print(json.dumps(dict(stats), indent=1), flush=True)
    if a.stats_file:
        json.dump(dict(stats), open(a.stats_file, "w"))


if __name__ == "__main__":
    asyncio.run(main())
