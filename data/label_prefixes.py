"""Phase 1: turn raw generated items into per-decision-point controller rows and request-level splits.

Decision points (full duplex, Revision 2 of PLAN.md): the controller ticks on EVERY word, plus a PAUSE event
whenever the speaker stops (end of utterance, or a mid-thought pause). A pause is visible to the controller
as the suffix " [pause]" on the partial utterance. TAKE_TURN is only ever gold at a pause.

Label rules (user floor), applied to a prefix w1..wk of an item with tier T:
  1. ambiguous item, after the DIVERGENCE point -> interject.
     Divergence = first word index k >= end of the ambiguity span where the normalized ambiguous prefix stops
     matching the matched control (case/punctuation-insensitive). Until then the two prefixes are the same input,
     so they must get the same label; after it, the user has moved on without resolving the ambiguity.
     If the request ends before diverging (it is a prefix of its control), the earliest gold point is the end pause.
  2. pause at the end of an unambiguous utterance (control/simple/endturn) -> take_turn.
     pause at the end of an ambiguous utterance -> interject.
  3. mid-thought pause (endturn items) -> wait.
  4. otherwise, at a clause boundary that is not the last word (word ends with , ; : or the next word is a
     conjunction like and/but/so/then/because) -> feed if T == t2 and nothing has been fed yet in this
     utterance; else backchannel if >= 10 words since the last feed/backchannel; else wait.
  5. otherwise -> wait.
Tier gold is attached only where a responder will actually be called: pause rows, feed rows and interject rows
(interject -> t1, the small model asks the clarifying question).

System floor (bargein items): one row per word-prefix of each interruption, gold continue / yield as generated
(prefixes shared by a continue and a yield interruption, e.g. 'ok', are dropped as conflicts).

Splits are by REQUEST: an ambiguous item and its control always land in the same split. Items from
HELDOUT_DOMAINS go only to test_heldout. Remaining items: 70/15/15 train/dev/test, seed 0.
Rows whose identical (state, question) appears with conflicting labels are dropped and counted; exact duplicate
rows are removed from train only (eval splits keep complete utterance streams).

Usage: python data/label_prefixes.py [--raw data/raw] [--out data/splits]
"""
import argparse, json, os, random, re, sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from controller.laya_questions import USER_FLOOR, SYSTEM_FLOOR, state_text  # noqa: E402

PAUSE = " [pause]"
CONJ = {"and", "but", "so", "then", "because", "or", "also", "plus", "although", "though", "which", "while"}
BACKCHANNEL_GAP = 10


def norm(w):
    return re.sub(r"[^\w']", "", w.lower())


def is_boundary(words, i):
    """Clause boundary after word i (0-based), excluding the last word."""
    if i >= len(words) - 1:
        return False
    return words[i][-1] in ",;:" or norm(words[i + 1]) in CONJ


def span_end(words, span):
    """0-based index of the word containing the last character of span within ' '.join(words)."""
    text = " ".join(words)
    j = text.find(span)
    if j < 0:
        return None
    end = j + len(span) - 1
    return text[:end + 1].count(" ")


def divergence(amb_words, ctl_words, start):
    """First index k >= start where normalized amb prefix differs from control; None if amb is a prefix of control."""
    for k in range(len(amb_words)):
        if k >= len(ctl_words) or norm(amb_words[k]) != norm(ctl_words[k]):
            return max(k, start)
    return None


def stream_labels(words, tier, interject_from=None, mid_pause_after=None, ambiguous=False):
    """Yield (prefix_text, action, tier_or_None) for every decision point of one utterance."""
    fed, since = False, 0
    out = []
    for i in range(len(words)):
        prefix = " ".join(words[:i + 1])
        since += 1
        if interject_from is not None and i >= interject_from:
            out.append((prefix, "interject", "t1"))
        elif is_boundary(words, i):
            if tier == "t2" and not fed:
                out.append((prefix, "feed", "t2")); fed, since = True, 0
            elif since >= BACKCHANNEL_GAP:
                out.append((prefix, "backchannel", None)); since = 0
            else:
                out.append((prefix, "wait", None))
        else:
            out.append((prefix, "wait", None))
        if mid_pause_after is not None and i == mid_pause_after:
            out.append((prefix + PAUSE, "wait", None))
    full = " ".join(words) + PAUSE
    out.append((full, "interject", "t1") if ambiguous else (full, "take_turn", tier))
    return out


def user_rows(history, words, tier, **kw):
    hist = [(t["speaker"], t["text"]) for t in history]
    rows = []
    for prefix, action, t in stream_labels(words, tier, **kw):
        expected = {"action": action}
        if t is not None:
            expected["tier"] = t
        rows.append({"state": state_text(hist, prefix), "questions": USER_FLOOR, "expected": expected})
    return rows


def rows_for_item(it):
    """Return (rows, meta) for one raw item; meta carries what eval needs (earliest gold point etc.)."""
    k = it["kind"]
    if k == "ambiguous":
        aw, cw = it["request"].split(), it["control"].split()
        e = span_end(aw, it["ambiguity_span"])
        if e is None:
            return [], None
        d = divergence(aw, cw, e)
        amb = user_rows(it["history"], aw, it["tier"], interject_from=d, ambiguous=True)
        ctl = user_rows(it["history"], cw, it["tier"])
        for r in amb:
            r["meta"] = {"role": "ambiguous"}
        for r in ctl:
            r["meta"] = {"role": "control"}
        meta = {"span_end": e, "earliest_interject": d if d is not None else len(aw), "n_words": len(aw)}
        return amb + ctl, meta
    if k == "simple":
        rows = user_rows(it["history"], it["request"].split(), it["tier"])
        for r in rows:
            r["meta"] = {"role": "simple"}
        return rows, {}
    if k == "endturn":
        w = it["request"].split()
        p = len(it["pause_after"].split()) - 1
        rows = user_rows([], w, it["tier"], mid_pause_after=p)
        for r in rows:
            r["meta"] = {"role": "endturn"}
        return rows, {"pause_after_word": p}
    if k == "bargein":
        rows = []
        for x in it["interruptions"]:
            uw = x["text"].strip().split()
            for j in range(len(uw)):  # the controller hears the interruption word by word
                st = state_text([("user", it["request"])], " ".join(uw[:j + 1]), floor="system", system_partial=it["cut_at"])
                rows.append({"state": st, "questions": SYSTEM_FLOOR, "expected": {"action": x["label"]},
                             "meta": {"role": "bargein", "kind": x.get("kind", ""), "word": j, "n_words": len(uw)}})
        return rows, {}
    return [], None


def dedupe_conflicts(rows, stats, drop_duplicates=True):
    """Drop every row whose identical (state, questions) carries conflicting labels. Exact duplicates are dropped
    only for training (drop_duplicates=True); eval splits keep them so every utterance stream stays complete."""
    seen = defaultdict(set)
    for r in rows:
        seen[(r["state"], tuple(r["questions"]))].add(json.dumps(r["expected"], sort_keys=True))
    out, dup = [], set()
    for r in rows:
        key = (r["state"], tuple(r["questions"]))
        if len(seen[key]) > 1:
            stats["dropped_conflict"] += 1
            continue
        if drop_duplicates and key in dup:
            stats["dropped_duplicate"] += 1
            continue
        dup.add(key)
        out.append(r)
    return out


def main():
    root = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(root, "raw"))
    ap.add_argument("--out", default=os.path.join(root, "splits"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow-unverified", action="store_true", help="fall back to raw <kind>.jsonl if not filtered")
    a = ap.parse_args()
    items = []
    for kind in ("ambiguous", "simple", "endturn", "bargein"):
        p = os.path.join(a.raw, f"{kind}.verified.jsonl")  # LLM-filtered items (data/verify_llm.py)
        if not os.path.exists(p) and a.allow_unverified:
            p = os.path.join(a.raw, f"{kind}.jsonl")
        if os.path.exists(p):
            print("reading", p)
            items += [json.loads(l) for l in open(p) if l.strip()]
    # dedupe near-identical requests (generator repeats itself across batches)
    seen, uniq = set(), []
    for it in items:
        sig = (it["kind"], norm(it.get("request", "")).strip() + "|" + " ".join(norm(w) for w in it.get("request", "").split()))
        if sig in seen:
            continue
        seen.add(sig); uniq.append(it)
    rng = random.Random(a.seed)
    rng.shuffle(uniq)
    stats = Counter(items_raw=len(items), items_unique=len(uniq))
    split_rows = defaultdict(list)
    split_items = defaultdict(list)
    for idx, it in enumerate(uniq):
        rows, meta = rows_for_item(it)
        if not rows:
            stats["items_unlabelable"] += 1
            continue
        if it.get("heldout"):
            sp = "test_heldout"
        else:
            u = rng.random()
            sp = "train" if u < 0.70 else ("dev" if u < 0.85 else "test")
        item_id = f"{it['kind']}-{idx:05d}"
        for r in rows:
            r["meta"].update(item_id=item_id, kind=it["kind"], domain=it.get("domain"))
        split_rows[sp] += rows
        split_items[sp].append(dict(it, item_id=item_id, label_meta=meta))
    os.makedirs(a.out, exist_ok=True)
    for sp in ("train", "dev", "test", "test_heldout"):
        rows = dedupe_conflicts(split_rows[sp], stats, drop_duplicates=(sp == "train"))
        with open(os.path.join(a.out, f"{sp}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        with open(os.path.join(a.out, f"{sp}_items.jsonl"), "w") as f:
            for it in split_items[sp]:
                f.write(json.dumps(it) + "\n")
        c = Counter(r["expected"]["action"] for r in rows)
        stats[f"{sp}_rows"] = len(rows); stats[f"{sp}_items"] = len(split_items[sp])
        print(sp, len(split_items[sp]), "items", len(rows), "rows", dict(c))
    print(json.dumps(dict(stats), indent=1))
    json.dump(dict(stats), open(os.path.join(a.out, "_stats.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
