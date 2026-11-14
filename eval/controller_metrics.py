"""Offline controller metrics (Phase 2/4).

  dump : python eval/controller_metrics.py dump --ckpt runs/laya/<name> --split dev   -> runs/preds/<name>/<split>.jsonl
  score: python eval/controller_metrics.py score --preds runs/preds/<name>/test.jsonl [--tau 0.5]
  tune : python eval/controller_metrics.py tune --preds runs/preds/<name>/dev.jsonl [--max-false 0.05]
         picks the interject threshold tau on dev: max item-level interject F1 subject to the false-interruption
         rate on controls <= max_false; prints the full sweep (precision/recall curve).

Item-level definitions (rows are replayed in stream order per item_id + role):
  interject detection : an utterance "interjects" at its first row whose decided action is interject.
  precision / recall  : TP = ambiguous utterances that interject at or after the earliest gold point;
                        premature = ambiguous utterances that interject before it (counted as errors, reported);
                        FP = unambiguous utterances (control, simple, endturn) that interject at all.
  false_interrupt     : FP rate over control utterances only (the matched pairs).
  timing offset       : predicted first interject index - earliest gold index, in words (TP only; the end pause
                        counts as index n_words).
  end of turn         : false cut-in = mid-thought pause row decided take_turn/interject; end-of-turn hit = the
                        end pause row of an unambiguous utterance decided take_turn.
  tier accuracy       : on end pause rows of unambiguous utterances (where a responder is actually called).
  barge-in            : an interruption counts as yield if any of its word prefixes decides yield; accuracy over
                        interruptions, plus mean words heard before yielding.
"""
import argparse, json, os, sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
PAUSE = " [pause]"


def decide(probs, paused, tau):
    p = dict(probs)
    if "yield" in p:
        return max(p, key=p.get)
    if not paused:
        p.pop("take_turn", None)
    if tau is not None and "interject" in p:
        if p["interject"] >= tau:
            return "interject"
        p.pop("interject")
    return max(p, key=p.get)


def dump(a):
    import laya, time
    agent = laya.load(a.ckpt)
    name = os.path.basename(os.path.normpath(a.ckpt)) if a.ckpt.startswith(("/", "runs", ".")) else a.ckpt.replace("/", "_")
    out = os.path.join(ROOT, "runs", "preds", a.name or name)
    os.makedirs(out, exist_ok=True)
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "data", "splits", f"{a.split}.jsonl"))]
    t0 = time.time()
    with open(os.path.join(out, f"{a.split}.jsonl"), "w") as f:
        for r in rows:
            t = time.perf_counter()
            res = agent.predict(r["state"], r["questions"])
            ms = 1000 * (time.perf_counter() - t)
            r["pred"] = {q: res["answers"][q]["probabilities"] for q in r["questions"]}
            r["ms"] = ms
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} rows to {out}/{a.split}.jsonl in {time.time() - t0:.0f}s")


def score(rows, tau=None):
    streams = defaultdict(list)
    for r in rows:
        m = r["meta"]
        key = (m["item_id"], m["role"], m.get("kind") if m["role"] == "bargein" else None,
               r["state"].rsplit(": ", 1)[-1].split()[0] if m["role"] == "bargein" else None)
        streams[(m["item_id"], m["role"])].append(r)
    tp = prem = fp = n_amb = n_ctl = fp_ctl = 0
    offsets, cut_in, n_mid, eot_hit, n_eot, tier_ok, n_tier = [], 0, 0, 0, 0, 0, 0
    by_unamb_role = defaultdict(lambda: [0, 0])
    y_ok = y_n = 0
    yield_words = []
    items_meta = load_items_meta()
    for (iid, role), rs in streams.items():
        if role == "bargein":
            groups = defaultdict(list)  # split back into interruptions: word index restarts at 0
            g = -1
            for r in rs:
                if r["meta"]["word"] == 0:
                    g += 1
                groups[g].append(r)
            for g, grs in groups.items():
                gold = grs[0]["expected"]["action"]
                first_y = next((r["meta"]["word"] for r in grs if decide(r["pred"]["action"], False, None) == "yield"), None)
                pred = "yield" if first_y is not None else "continue"
                y_ok += pred == gold; y_n += 1
                if gold == "yield" and first_y is not None:
                    yield_words.append(first_y + 1)
            continue
        dec = [decide(r["pred"]["action"], r["state"].endswith(PAUSE), tau) for r in rs]
        first_int = next((i for i, d in enumerate(dec) if d == "interject"), None)
        # stream index -> word index: pause rows sit after their word, the final pause = n_words
        word_idx, w = [], -1
        for r in rs:
            w = w if r["state"].endswith(PAUSE) else w + 1
            word_idx.append(w if not r["state"].endswith(PAUSE) or r is not rs[-1] else w + 1)
        if role == "ambiguous":
            n_amb += 1
            earliest = items_meta.get(iid, {}).get("earliest_interject")
            if first_int is not None:
                wi = word_idx[first_int]
                if earliest is not None and wi < earliest:
                    prem += 1
                else:
                    tp += 1
                    if earliest is not None:
                        offsets.append(wi - earliest)
            continue
        if first_int is not None:
            fp += 1; by_unamb_role[role][0] += 1
        by_unamb_role[role][1] += 1
        if role == "control":
            n_ctl += 1; fp_ctl += first_int is not None
        for r, d in zip(rs[:-1], dec[:-1]):
            if r["state"].endswith(PAUSE):
                n_mid += 1; cut_in += d in ("take_turn", "interject")
        last = rs[-1]
        n_eot += 1; eot_hit += dec[-1] == "take_turn"
        if "tier" in last["expected"] and "tier" in last["pred"]:
            n_tier += 1
            tier_ok += max(last["pred"]["tier"], key=last["pred"]["tier"].get) == last["expected"]["tier"]
    prec = tp / (tp + fp + prem) if (tp + fp + prem) else 0.0
    rec = tp / n_amb if n_amb else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    row_acc = sum(decide(r["pred"]["action"], r["state"].endswith(PAUSE), tau) == r["expected"]["action"] for r in rows) / max(1, len(rows))
    ms = [r["ms"] for r in rows if "ms" in r]
    return dict(tau=tau, interject_precision=round(prec, 4), interject_recall=round(rec, 4), interject_f1=round(f1, 4),
                premature_rate=round(prem / n_amb, 4) if n_amb else None,
                false_interrupt_controls=round(fp_ctl / n_ctl, 4) if n_ctl else None,
                false_interrupt_by_role={k: round(v[0] / v[1], 4) for k, v in by_unamb_role.items()},
                timing_offset_words_mean=round(sum(offsets) / len(offsets), 3) if offsets else None,
                timing_offset_words_median=sorted(offsets)[len(offsets) // 2] if offsets else None,
                false_cutin_mid_pause=round(cut_in / n_mid, 4) if n_mid else None,
                end_of_turn_take_rate=round(eot_hit / n_eot, 4) if n_eot else None,
                tier_acc_at_turn=round(tier_ok / n_tier, 4) if n_tier else None,
                yield_acc=round(y_ok / y_n, 4) if y_n else None,
                yield_words_heard_mean=round(sum(yield_words) / len(yield_words), 3) if yield_words else None,
                row_action_acc=round(row_acc, 4), ms_median=sorted(ms)[len(ms) // 2] if ms else None,
                n=dict(ambiguous=n_amb, controls=n_ctl, mid_pauses=n_mid, interruptions=y_n, rows=len(rows)))


_ITEMS = None


def load_items_meta():
    global _ITEMS
    if _ITEMS is None:
        _ITEMS = {}
        d = os.path.join(ROOT, "data", "splits")
        for sp in ("train", "dev", "test", "test_heldout"):
            p = os.path.join(d, f"{sp}_items.jsonl")
            if os.path.exists(p):
                for l in open(p):
                    it = json.loads(l)
                    _ITEMS[it["item_id"]] = it.get("label_meta") or {}
    return _ITEMS


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump"); d.add_argument("--ckpt", required=True); d.add_argument("--split", required=True); d.add_argument("--name", default="")
    s = sub.add_parser("score"); s.add_argument("--preds", required=True); s.add_argument("--tau", type=float, default=None)
    t = sub.add_parser("tune"); t.add_argument("--preds", required=True); t.add_argument("--max-false", type=float, default=0.05)
    a = ap.parse_args()
    if a.cmd == "dump":
        return dump(a)
    rows = [json.loads(l) for l in open(a.preds)]
    if a.cmd == "score":
        print(json.dumps(score(rows, a.tau), indent=1))
        return
    sweep = [score(rows, tau) for tau in [None] + [round(x * 0.05, 2) for x in range(1, 20)]]
    for m in sweep:
        print(f"tau={m['tau']}  P={m['interject_precision']:.3f} R={m['interject_recall']:.3f} F1={m['interject_f1']:.3f} "
              f"false_ctl={m['false_interrupt_controls']} premature={m['premature_rate']}")
    ok = [m for m in sweep if m["tau"] is not None and (m["false_interrupt_controls"] or 0) <= a.max_false]
    best = max(ok or sweep, key=lambda m: m["interject_f1"])
    print("CHOSEN", json.dumps(best))
    json.dump(dict(chosen=best, sweep=sweep, max_false=a.max_false), open(a.preds.replace(".jsonl", "_tune.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
