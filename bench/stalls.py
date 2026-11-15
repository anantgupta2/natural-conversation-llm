"""Find (and optionally delete) benchmark samples whose simulation saw an LLM stall.

python bench/stalls.py rebut_v7            list samples with any measured TTFT > --max-ttft s
python bench/stalls.py rebut_v7 --delete   remove their outputs so bench/run_audio.py regenerates them

Why: run_audio runs several samples concurrently in one asyncio loop, and file/GPU work is synchronous. When the
shared filesystem hangs (seen 11-15 14:53-15:08 on two nodes at once), one sample blocks the loop and every
in-flight LLM request of the others measures the whole hang as its time to first token (up to 940 s), which the
simulator then plays out as a real delay. Normal TTFT is ~0.2 s (p95 0.5 s, max seen 2.5 s).
"""
import argparse, glob, json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def stalled(sim_path, max_ttft):
    ev = json.load(open(sim_path))["events"]
    return max((e.get("ttft") or 0.0) for e in ev) if ev else 0.0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--max-ttft", type=float, default=5.0)
    ap.add_argument("--delete", action="store_true")
    a = ap.parse_args()
    n_all, bad = 0, []
    for sim in sorted(glob.glob(os.path.join(ROOT, "runs", "bench", "*", "*", a.tag, "*", "sim*.json"))):
        n_all += 1
        m = stalled(sim, a.max_ttft)
        if m > a.max_ttft:
            bad.append((sim, m))
    for sim, m in bad:
        d, name = os.path.dirname(sim), os.path.basename(sim)
        out = "output.wav" if name == "sim.json" else name[len("sim_"):-len(".json")] + ".wav"
        print(f"{os.path.relpath(d, ROOT)} {out} max_ttft={m:.1f}s")
        if a.delete:
            for f in (os.path.join(d, out), sim):
                if os.path.exists(f):
                    os.remove(f)
    print(f"{len(bad)}/{n_all} simulations stalled (TTFT > {a.max_ttft} s){' -> deleted' if a.delete else ''}")
