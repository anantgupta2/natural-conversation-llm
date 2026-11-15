"""Points-and-rebuttal test: the user makes 3-4 points in a row; the system should cut in right after a wrong
point (error items), may rebut a debatable one (opinion items), and should stay quiet until the end on
neutral items. Items: data/debate/items.jsonl (28, hand-written).

python bench/run_debate.py --controller rebut [--fake-tiers]
User audio: Kokoro (voice am_michael), sentences joined by GAP_S of silence. Then the same path as the audio
benchmarks: Parakeet words -> bench/audio_sim.simulate -> Kokoro output. Writes runs/debate/<tag>/<id>/ and
runs/debate/<tag>_summary.json. Interjection text is kept for reading/judging.
"""
import argparse, asyncio, json, os, statistics, sys

import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bench.audio_sim import ASR_DELAY_S, Speaker, simulate  # noqa: E402
from bench.run_audio import ASR, OUT_SR, Kokoro, render  # noqa: E402
from bench.run_synthetic import make_controller  # noqa: E402
from system.tiers import FakeTier, LLMTier, canned  # noqa: E402

GAP_S = 0.6
LATE_S = 3.0  # an error correction counts if it starts before the error sentence ends + LATE_S (and before the end)


def build_input(item, tts, path):
    pieces, spans, t = [], [], 0.0
    for s in item["sentences"]:
        a, _ = tts(s)
        spans.append((t, t + len(a) / OUT_SR))
        pieces += [a, np.zeros(int(GAP_S * OUT_SR), np.float32)]
        t += len(a) / OUT_SR + GAP_S
    sf.write(path, np.concatenate(pieces[:-1]), OUT_SR)
    return spans


def score(item, spans, segs):
    end = spans[-1][1]
    mid = [s for s in segs if s["start"] < end + ASR_DELAY_S and s["kind"] in ("interject", "answer")]
    after = [s for s in segs if s["start"] >= end and s["kind"] in ("answer", "interject")]
    r = dict(id=item["id"], kind=item["kind"], n_mid=len(mid),
             mid=[dict(start=round(s["start"], 2), kind=s["kind"], text=s["text"],
                       after_sentence=sum(1 for a, b in spans if b <= s["start"]) - 1) for s in mid],
             end_latency=round(after[0]["start"] - end, 3) if after else None,
             n_backchannel=sum(s["kind"] == "backchannel" for s in segs))
    if item["kind"] == "error":
        es, ee = spans[item["error_idx"]]
        inter = [m["start"] for m in r["mid"] if m["kind"] == "interject"]  # a full reply that agrees is not a catch
        hit = [t for t in inter if es <= t <= ee + LATE_S]  # an earlier rebuttal of another claim does not block it
        r["early"] = any(t < es for t in inter)  # cut in before the mistake (e.g. rebutted the opening claim)
        r["caught"] = bool(hit)
        r["catch_latency"] = round(hit[0] - ee, 3) if hit else None
    return r


def summarize(rows, tag):
    by = lambda k: [r for r in rows if r["kind"] == k]
    rate = lambda xs, f: round(sum(map(f, xs)) / len(xs), 3) if xs else None
    e = by("error")
    lat = [r["catch_latency"] for r in e if r["catch_latency"] is not None]
    ends = [r["end_latency"] for r in rows if r["end_latency"] is not None]
    return dict(tag=tag, n=len(rows),
                error_caught=rate(e, lambda r: r["caught"]), error_early=rate(e, lambda r: r["early"]),
                error_catch_latency_median=round(statistics.median(lat), 3) if lat else None,
                opinion_rebut_rate=rate(by("opinion"), lambda r: any(m["kind"] == "interject" for m in r["mid"])),
                neutral_false_cutin_rate=rate(by("neutral"), lambda r: any(m["kind"] == "interject" for m in r["mid"])),
                early_reply_rate=rate(rows, lambda r: any(m["kind"] == "answer" for m in r["mid"])),
                end_latency_median=round(statistics.median(ends), 3) if ends else None,
                backchannels_per_item=rate(rows, lambda r: r["n_backchannel"]),
                interjections_per_item=rate(rows, lambda r: sum(m["kind"] == "interject" for m in r["mid"])))


def rescore(tag):
    """Recompute the summary from saved runs/debate/<tag>/<id>/sim.json (after a metric change)."""
    items = [json.loads(l) for l in open(os.path.join(ROOT, "data", "debate", "items.jsonl"))]
    rows = []
    for it in items:
        sim = json.load(open(os.path.join(ROOT, "runs", "debate", tag, it["id"], "sim.json")))
        rows.append(score(it, [tuple(x) for x in sim["spans"]], sim["segments"]))
    s = summarize(rows, tag)
    json.dump(dict(summary=s, items=rows), open(os.path.join(ROOT, "runs", "debate", f"{tag}_summary.json"), "w"), indent=1)
    print("SUMMARY", json.dumps(s))


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--controller", required=True)
    ap.add_argument("--rescore", action="store_true", help="only recompute metrics from saved sim.json")
    ap.add_argument("--fake-tiers", action="store_true")
    a = ap.parse_args()
    if a.rescore:
        return rescore(a.controller.replace("laya:", "laya_").replace("/", "_"))
    items = [json.loads(l) for l in open(os.path.join(ROOT, "data", "debate", "items.jsonl"))]
    tag = a.controller.replace("laya:", "laya_").replace("/", "_")
    out = os.path.join(ROOT, "runs", "debate", tag)
    os.makedirs(out, exist_ok=True)
    user_tts, speaker, asr = Kokoro("am_michael"), Speaker(Kokoro()), ASR()
    ctl = make_controller(a.controller, "dev")
    tiers = ({"t1": FakeTier("t1"), "t2": FakeTier("t2")} if a.fake_tiers else {"t1": LLMTier("t1"), "t2": LLMTier("t2")})
    rows = []
    if not a.fake_tiers:  # warm the LLM servers so first-request compile time is not counted (31 s TTFT seen 11-15)
        for _ in range(3):
            await asyncio.gather(*(t.warm([], "Hello, how are you today?") for t in tiers.values()))
    for it in items:  # sequential: few items, and timing stays clean
        d = os.path.join(out, it["id"]); os.makedirs(d, exist_ok=True)
        wav = os.path.join(d, "input.wav")
        spans = build_input(it, user_tts, wav)
        words = asr.words(wav, os.path.join(d, "asr.json"))
        dur = sf.info(wav).duration
        res = await simulate(words, ctl, tiers, speaker, canned, end_time=dur)
        sf.write(os.path.join(d, "output.wav"), render(res["segments"], speaker, dur), OUT_SR)
        json.dump(dict(spans=spans, segments=res["segments"], events=res["events"]), open(os.path.join(d, "sim.json"), "w"),
                  indent=1, default=str)
        r = score(it, spans, res["segments"]); rows.append(r)
        print(json.dumps(r)[:400], flush=True)
    s = summarize(rows, tag)
    json.dump(dict(summary=s, items=rows), open(os.path.join(ROOT, "runs", "debate", f"{tag}_summary.json"), "w"), indent=1)
    print("SUMMARY", json.dumps(s))


if __name__ == "__main__":
    asyncio.run(main())
