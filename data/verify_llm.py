"""Phase 1: LLM consistency filter over raw items (same self-hosted model, thinking ON for careful checking).

Checks (all must pass to keep the item):
  ambiguous: request genuinely ambiguous given history; ambiguity_span is what causes it; control is unambiguous;
             control matches the "intended" reading; control differs from request only in resolving the ambiguity.
  endturn  : the text up to pause_after is clearly incomplete; the full request is complete.
  bargein  : every continue is a backchannel/agreement; every yield really asks the assistant to stop or change.
  simple   : the tier label fits (t0 needs no content; t1 is answerable in one short sentence).
Writes data/raw/<kind>.verified.jsonl (kept items) and data/raw/<kind>.verdicts.jsonl (all verdicts, resumable).
The same model generated the data, so this filter is a consistency check, not an independent annotation; the
manual Gate-B sample is the independent check.
"""
import argparse, asyncio, json, os, re
from openai import AsyncOpenAI

RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw")
MODEL = "qwen3.8-27b"

Q = {
    "ambiguous": """Check this test item for an assistant that should ask clarifying questions.
Prior dialogue: {history}
Ambiguous request: "{request}"
Claimed ambiguous span: "{ambiguity_span}"
Readings: {readings}
Intended reading: "{intended}"
Control (should be unambiguous and match the intended reading): "{control}"

Answer each with true/false:
a) genuinely_ambiguous: given the prior dialogue, a careful human assistant would need to ask before acting on the request.
b) span_correct: the claimed span is what makes it ambiguous.
c) control_unambiguous: the control can be acted on without asking.
d) control_matches_intended: the control means exactly the intended reading.
e) minimal_edit: the control differs from the request only in what resolves the ambiguity.""",
    "endturn": """A user speaking to an assistant paused after: "{pause_after}"
The full utterance was: "{request}"
Answer with true/false:
a) prefix_incomplete: at the pause the request is clearly unfinished (replying would cut the user off).
b) full_complete: the full utterance is a complete request.""",
    "bargein": """The assistant was saying: "{cut_at} ..." in reply to "{request}". The user then said each of these:
{interruptions}
For each numbered line answer true/false for label_correct: "continue" lines must be only backchannels/agreement
(the assistant should keep talking); "yield" lines must really ask the assistant to stop, change or answer something else.""",
    "simple": """A user said to an assistant: "{request}" (prior dialogue: {history}). Claimed tier: {tier}
(t0 = greeting/thanks/acknowledgment, a canned reply is enough; t1 = short simple request answerable in one sentence).
Answer with true/false: a) tier_correct.""",
}
FMT = ('Think briefly, then output ONLY a JSON object on the last line, e.g. {{"a": true, "b": false}} '
       '(for barge-in: {{"1": true, "2": true, ...}}).')


def fill(kind, it):
    d = dict(it)
    d["history"] = json.dumps(it.get("history", []))
    if kind == "bargein":
        d["interruptions"] = "\n".join(f'{i + 1}. [{x["label"]}] "{x["text"]}"' for i, x in enumerate(it["interruptions"]))
    return Q[kind].format(**d) + "\n" + FMT


def last_json(text):
    for m in reversed(list(re.finditer(r"\{[^{}]*\}", text or ""))):
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
    return None


def item_key(it):
    return it["job"] + "|" + it.get("request", "")[:80]


async def check(client, sem, kind, it, out):
    async with sem:
        v = None
        for attempt in range(2):
            try:
                r = await client.chat.completions.create(
                    model=MODEL, messages=[{"role": "user", "content": fill(kind, it)}], temperature=0.0,
                    max_tokens=6000, extra_body={"chat_template_kwargs": {"enable_thinking": True}})
                v = last_json(r.choices[0].message.content)
                if v is not None:
                    break
            except Exception:
                pass
        out.write(json.dumps({"key": item_key(it), "kind": kind, "verdict": v}) + "\n"); out.flush()


def keep(kind, it, v):
    if not isinstance(v, dict):
        return None
    if kind == "bargein":
        ints = [x for i, x in enumerate(it["interruptions"]) if v.get(str(i + 1)) is True]
        labels = {x["label"] for x in ints}
        return dict(it, interruptions=ints) if labels == {"continue", "yield"} else None
    return it if v and all(val is True for val in v.values()) else None


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--concurrency", type=int, default=32)
    a = ap.parse_args()
    client = AsyncOpenAI(base_url=a.endpoint, api_key="EMPTY", timeout=900)
    sem = asyncio.Semaphore(a.concurrency)
    for kind in ("ambiguous", "endturn", "bargein", "simple"):
        src = os.path.join(RAW, f"{kind}.jsonl")
        if not os.path.exists(src):
            continue
        items = [json.loads(l) for l in open(src) if l.strip()]
        vpath = os.path.join(RAW, f"{kind}.verdicts.jsonl")
        done = {json.loads(l)["key"] for l in open(vpath)} if os.path.exists(vpath) else set()
        todo = [it for it in items if item_key(it) not in done]
        print(kind, len(items), "items,", len(todo), "to check", flush=True)
        with open(vpath, "a") as out:
            await asyncio.gather(*(check(client, sem, kind, it, out) for it in todo))
        verdicts = {}
        for l in open(vpath):
            r = json.loads(l); verdicts[r["key"]] = r["verdict"]
        kept = [k for k in (keep(kind, it, verdicts.get(item_key(it))) for it in items) if k is not None]
        with open(os.path.join(RAW, f"{kind}.verified.jsonl"), "w") as f:
            for it in kept:
                f.write(json.dumps(it) + "\n")
        fails = {}
        for it in items:
            v = verdicts.get(item_key(it))
            if isinstance(v, dict):
                for q, val in v.items():
                    if val is not True:
                        fails[q] = fails.get(q, 0) + 1
            else:
                fails["unparsed"] = fails.get("unparsed", 0) + 1
        print(f"{kind}: kept {len(kept)}/{len(items)}; failed checks {fails}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
