"""Gate B: export a stratified sample of labelled items for human review as Markdown.

python data/verify_sample.py [--n 30] [--split train] [--out notes/GATE_B_SAMPLE.md]
Per item: the raw fields, then the label stream (word-level actions; only non-wait decisions are marked so the
stream stays readable: [FEED], [BC], [INTERJECT], and the pause rows).
"""
import argparse, json, os, random
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QUOTA = {"ambiguous": 14, "endturn": 6, "bargein": 5, "simple": 5}
MARK = {"feed": "[FEED]", "backchannel": "[BC]", "interject": "[INTERJECT]", "take_turn": "[TAKE_TURN]"}


def stream_view(rows):
    out, prev = [], None
    for r in rows:
        txt = r["state"].rsplit("\n", 1)[-1].split(": ", 1)[-1]
        a = r["expected"]["action"]
        if txt.endswith("[pause]"):
            out.append(f"<pause:{a}>")
            continue
        w = txt.split()[-1]
        out.append(w + (" " + MARK[a] if a in MARK else ""))
    return " ".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", default=os.path.join(ROOT, "notes", "GATE_B_SAMPLE.md"))
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    sp = os.environ.get("SPLITS_DIR", os.path.join(ROOT, "data", "splits"))
    items = [json.loads(l) for l in open(os.path.join(sp, f"{a.split}_items.jsonl"))]
    # stream rows are complete in eval splits only; rebuild them from the item for review
    import sys
    sys.path.insert(0, os.path.join(ROOT, "data"))
    import label_prefixes as L
    rng = random.Random(a.seed)
    by = defaultdict(list)
    for it in items:
        by[it["kind"]].append(it)
    lines = [f"# Gate B review sample ({a.split}, seed {a.seed})", "",
             "Check per item: is it realistic? is the label right? For ambiguous items also: is the request really",
             "ambiguous, is the control really unambiguous and does it match the intended reading, and is the first",
             "[INTERJECT] at a sensible point? Mark each item OK / FIX / DROP.", ""]
    k = 0
    for kind, q in QUOTA.items():
        pick = rng.sample(by[kind], min(q, len(by[kind])))
        lines.append(f"## {kind} ({len(pick)} of {len(by[kind])})\n")
        for it in pick:
            k += 1
            rows, meta = L.rows_for_item(it)
            lines.append(f"### {k}. {it['item_id']} ({it.get('domain')}, {it.get('subtype')})")
            if it.get("history"):
                lines.append("History: " + " / ".join(f"{h['speaker']}: {h['text']}" for h in it["history"]))
            if kind == "ambiguous":
                lines += [f"- Request: {it['request']}", f"- Ambiguous span: `{it['ambiguity_span']}`",
                          f"- Readings: {it['readings']}", f"- Intended: {it['intended']}",
                          f"- Clarifying question: {it['clarifying_question']}", f"- Control: {it['control']}",
                          f"- Tier: {it['tier']}; earliest interject at word {meta['earliest_interject']}",
                          f"- Stream (ambiguous): {stream_view([r for r in rows if r['meta']['role'] == 'ambiguous'])}",
                          f"- Stream (control): {stream_view([r for r in rows if r['meta']['role'] == 'control'])}"]
            elif kind == "endturn":
                lines += [f"- Request: {it['request']}", f"- Mid-thought pause after: `{it['pause_after']}`",
                          f"- Tier: {it['tier']}", f"- Stream: {stream_view(rows)}"]
            elif kind == "bargein":
                lines += [f"- Request: {it['request']}", f"- Assistant was saying: {it['cut_at']} ...",
                          "- Interruptions: " + "; ".join(f"\"{x['text']}\" -> {x['label']}" for x in it["interruptions"])]
            else:
                lines += [f"- Request: {it['request']}", f"- Tier: {it['tier']}"]
            lines += ["- Verdict: ", ""]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w").write("\n".join(lines))
    print("wrote", a.out, k, "items")


if __name__ == "__main__":
    main()
