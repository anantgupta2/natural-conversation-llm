"""Find (and optionally delete) benchmark samples whose simulation saw an LLM stall or a slow TTS synthesis.

python bench/stalls.py rebut_v7            list samples with any measured TTFT > --max-ttft s
python bench/stalls.py rebut_v7 --delete   remove their outputs so bench/run_audio.py regenerates them

Why: run_audio runs several samples concurrently in one asyncio loop, and file/GPU work is synchronous. When the
shared filesystem hangs (seen 11-15 14:53-15:08 on two nodes at once), one sample blocks the loop and every
in-flight LLM request of the others measures the whole hang as its time to first token (up to 940 s), which the
simulator then plays out as a real delay. Normal TTFT is ~0.2 s (p95 0.5 s, max seen 2.5 s).
Slow synthesis (11-15): Speaker cached each text's synthesis time, and the first "mhm" of a process on a cold Kokoro
took 10-48 s, so every backchannel of that run started that late (fixed in Speaker). Older sim.json files have no
synth field, so the delay is inferred: a backchannel spoken > 1 s after the decision that triggered it, or a reply
whose start is > 1.5 s after decision + TTFT without queueing behind earlier speech.
"""
import argparse, glob, json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def stalled(sim_path, max_ttft):
    ev = json.load(open(sim_path))["events"]
    return max((e.get("ttft") or 0.0) for e in ev) if ev else 0.0


def synth_delay(sim_path):
    j = json.load(open(sim_path))
    ev, ends = j["events"], [s["end"] for s in j["segments"]]
    worst = max([e["synth"] for e in ev if e.get("ev") == "speak" and "synth" in e] or [0.0])
    for a, b in zip(ev, ev[1:]):  # backchannel right after its trigger (check pass, or a decide = backchannel)
        if b.get("ev") == "speak" and b.get("kind") == "backchannel" and "synth" not in b and (
                a.get("ev") == "check_pass" or (a.get("ev") == "decide" and a.get("action") == "backchannel")):
            worst = max(worst, b["t"] - a["t"])
    for e in ev:  # replies: start vs ready (decision + TTFT), unless queued behind earlier speech
        if e.get("ev") in ("take_turn", "interject") and e.get("start") is not None and e.get("ttft") is not None:
            if not any(abs(e["start"] - x) < 1e-6 for x in ends):
                worst = max(worst, e["start"] - (e["t"] + e["ttft"]) - 1.0)  # minus a normal first-sentence synth
    return worst


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--max-ttft", type=float, default=5.0)
    ap.add_argument("--max-synth", type=float, default=1.5)
    ap.add_argument("--delete", action="store_true")
    a = ap.parse_args()
    n_all, bad = 0, []
    for sim in sorted(glob.glob(os.path.join(ROOT, "runs", "bench", "*", "*", a.tag, "*", "sim*.json"))):
        n_all += 1
        m, sd = stalled(sim, a.max_ttft), synth_delay(sim)
        if m > a.max_ttft or sd > a.max_synth:
            bad.append((sim, m, sd))
    for sim, m, sd in bad:
        d, name = os.path.dirname(sim), os.path.basename(sim)
        out = "output.wav" if name == "sim.json" else name[len("sim_"):-len(".json")] + ".wav"
        print(f"{os.path.relpath(d, ROOT)} {out} max_ttft={m:.1f}s synth_delay={sd:.1f}s")
        if a.delete:
            for f in (os.path.join(d, out), sim):
                if os.path.exists(f):
                    os.remove(f)
    print(f"{len(bad)}/{n_all} simulations stalled (TTFT > {a.max_ttft} s or synthesis delay > {a.max_synth} s){' -> deleted' if a.delete else ''}")
