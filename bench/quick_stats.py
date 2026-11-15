"""Judge-free quick stats from sim.json files, for fast iteration (official scores come from bench/score.sh).

python bench/quick_stats.py rebut silence      (only samples present for ALL given tags are compared)
Per task: cut-in rate = share of samples where the system starts non-backchannel speech before the user's input
ends (pause handling: lower is better); interjections/sample; backchannels/sample; first-response latency after
the input ends. MIB rows split error (even id) vs correct (odd id) items: speech before the user finishes.
"""
import glob, json, os, statistics, sys

import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def stats(task_dir, tag, ids):
    out = dict(n=len(ids), cutin=0, inter=0, bc=0, lat=[])
    for i in ids:
        d = os.path.join(task_dir, tag, i)
        j = json.load(open(os.path.join(d, "sim.json")))
        wav = os.path.join(d, "input.wav")
        end = sf.info(wav).duration + j.get("shift", 0.0)
        segs = j["segments"]
        speech = [s for s in segs if s["kind"] != "backchannel"]
        out["cutin"] += any(s["start"] < end for s in speech)
        out["inter"] += sum(s["kind"] == "interject" for s in segs)
        out["bc"] += sum(s["kind"] == "backchannel" for s in segs)
        after = [s["start"] - end for s in speech if s["start"] >= end]
        if after:
            out["lat"].append(min(after))
    n = max(1, out["n"])
    return dict(n=out["n"], cutin_rate=round(out["cutin"] / n, 3), interjections=round(out["inter"] / n, 2),
                backchannels=round(out["bc"] / n, 2),
                end_latency_med=round(statistics.median(out["lat"]), 2) if out["lat"] else None)


if __name__ == "__main__":
    tags = sys.argv[1:]
    for task_dir in sorted(glob.glob(os.path.join(ROOT, "runs", "bench", "*", "*"))):
        if os.path.basename(task_dir).startswith("_"):
            continue
        sets = [{os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(task_dir, t, "*", "sim.json"))} for t in tags]
        ids = sorted(set.intersection(*sets)) if sets and all(sets) else []
        if not ids:
            continue
        groups = {"all": ids}
        if "/mib/" in task_dir:
            groups = {"err": [i for i in ids if int(i) % 2 == 0], "ok": [i for i in ids if int(i) % 2 == 1]}
        for g, gi in groups.items():
            print(os.path.basename(task_dir), g, " | ".join(f"{t}: {stats(task_dir, t, gi)}" for t in tags))
