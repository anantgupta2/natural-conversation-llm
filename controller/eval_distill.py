"""Score a trained Laya on the distillation dev rows and pick its decision thresholds.

python controller/eval_distill.py runs/laya/distill_v1 [--dev data/distill/dev_all.jsonl]
Per decision key (rebut, done_short, done_long, addressed) and per label source (llm = rebut_v10's decisions,
ami = human turn ends): accuracy, F1 of the "yes" class and base rate at threshold 0.5, and the threshold in
[0.05, 0.95] that maximises agreement with the LLM labels (balanced accuracy, so rare "yes" decisions such as
rebuttals are not traded away). Writes <ckpt>/thresholds.json (read by bench/run_synthetic rebut_laya) and
<ckpt>/eval_dev.json. Also times one decision (median ms over the first 200 rows).
"""
import argparse, json, os, statistics, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def key_of(r):
    q = r["meta"]["q"]
    return q + ("_" + r["meta"]["stage"] if q == "done" else "")


def metrics(ps, ys, tau):
    tp = sum(p >= tau and y for p, y in zip(ps, ys)); fp = sum(p >= tau and not y for p, y in zip(ps, ys))
    fn = sum(p < tau and y for p, y in zip(ps, ys)); tn = len(ys) - tp - fp - fn
    acc = (tp + tn) / max(1, len(ys))
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    bal = 0.5 * (tp / max(1, tp + fn) + tn / max(1, tn + fp))
    return dict(n=len(ys), acc=round(acc, 4), f1=round(f1, 4), bal_acc=round(bal, 4), base_rate=round(sum(ys) / max(1, len(ys)), 3),
                pred_rate=round((tp + fp) / max(1, len(ys)), 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--dev", default=os.path.join(ROOT, "data", "distill", "dev_all.jsonl"))
    ap.add_argument("--out", default=None, help="where thresholds/eval go (default: the checkpoint dir); needed for a hub id")
    a = ap.parse_args()
    out_dir = a.out or a.ckpt
    os.makedirs(out_dir, exist_ok=True)
    import laya
    agent = laya.load(a.ckpt)
    rows = [json.loads(l) for l in open(a.dev)]
    ps, ms = [], []
    for k, r in enumerate(rows):
        t = time.perf_counter()
        out = agent.predict(r["state"], r["questions"])
        if k < 200:
            ms.append(1000 * (time.perf_counter() - t))
        ps.append(out["answers"][r["meta"]["q"]]["noul"])
    res, th = {"ms_median": round(statistics.median(ms), 1)}, {}
    for key in sorted({key_of(r) for r in rows}):
        for src in ("llm", "ami"):
            idx = [i for i, r in enumerate(rows) if key_of(r) == key and r["meta"]["source"] == src]
            if not idx:
                continue
            p = [ps[i] for i in idx]; y = [rows[i]["expected"][rows[i]["meta"]["q"]] for i in idx]
            m = metrics(p, y, 0.5)
            if src == "llm":
                best = max((metrics(p, y, t / 100)["bal_acc"], t / 100) for t in range(5, 96))
                th[key] = best[1]
                m["tau"], m["at_tau"] = best[1], metrics(p, y, best[1])
            res[f"{key}/{src}"] = m
            print(f"{key:12s} {src}: {json.dumps(m)}", flush=True)
    json.dump(th, open(os.path.join(out_dir, "thresholds.json"), "w"), indent=1)
    json.dump(res, open(os.path.join(out_dir, "eval_dev.json"), "w"), indent=1)
    print("thresholds", th, "ms", res["ms_median"])


if __name__ == "__main__":
    main()
