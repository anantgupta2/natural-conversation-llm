"""One table of benchmark scores per controller tag, read from runs/bench/scores/<tag>/ and the sample folders.

python bench/summarize.py silence laya0
v1.5 latencies: stop = length of the model/user overlap that ends after the interruption starts (metadata
timestamps[0]); response = gap from the user's speech end to the model's next start, first one after the
interruption ends (timestamps[1]). Medians over samples with that event; n shown.
"""
import glob, json, os, re, statistics, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def grab(path, pat, cast=float):
    if not os.path.exists(path):
        return None
    m = re.findall(pat, open(path, errors="ignore").read())
    return cast(m[-1]) if m else None


def v15_timing(tag, task):
    stops, resps = [], []
    for d in glob.glob(os.path.join(ROOT, "runs/bench/fdb", f"v1.5_{task}", tag, "*")):
        li, md = os.path.join(d, "latency_intervals.json"), os.path.join(d, "metadata.json")
        if not (os.path.exists(li) and os.path.exists(md)):
            continue
        t0, t1 = json.load(open(md))["timestamps"][:2]
        lat = json.load(open(li))
        s = [e - b for b, e in lat["latency_stop_list"] if e > t0 and b < t1 + 0.5]
        r = [e - b for b, e in lat["latency_resp_list"] if b >= t1 - 0.3]
        if s: stops.append(s[0])
        if r: resps.append(r[0])
    med = lambda x: round(statistics.median(x), 3) if x else None
    return med(stops), len(stops), med(resps), len(resps)


def row(tag):
    S = os.path.join(ROOT, "runs/bench/scores", tag)
    r = {"tag": tag}
    r["pause_candor_TOR(lower=better)"] = grab(f"{S}/v1.0_candor_pause_handling.eval.log", r"Average take turn:\s+([\d.]+)")
    r["pause_synth_TOR(lower=better)"] = grab(f"{S}/v1.0_synthetic_pause_handling.eval.log", r"Average take turn:\s+([\d.]+)")
    r["turntake_TOR"] = grab(f"{S}/v1.0_candor_turn_taking.eval.log", r"Average take turn:\s+([\d.]+)")
    r["turntake_latency_s"] = grab(f"{S}/v1.0_candor_turn_taking.eval.log", r"Average latency:\s+([\d.]+)")
    r["bc_JSD(lower=better)"] = grab(f"{S}/v1.0_icc_backchannel.eval.log", r"JSD - Mean:\s+([\d.]+)")
    r["bc_freq"] = grab(f"{S}/v1.0_icc_backchannel.eval.log", r"Frequency - Mean:\s+([\d.]+)")
    r["bc_TOR(lower=better)"] = grab(f"{S}/v1.0_icc_backchannel.eval.log", r"TOR - Mean:\s+([\d.]+)")
    f = f"{S}/v1.0_synthetic_user_interruption.eval.log"
    r["interrupt_judge(0-5)"] = grab(f, r"Average rating:\s+([\d.]+)")
    r["interrupt_TOR"] = grab(f, r"Average take turn:\s+([\d.]+)")
    r["interrupt_latency_s"] = grab(f, r"Average latency:\s+([\d.]+)")
    for t in ["user_interruption", "user_backchannel", "talking_to_other", "background_speech"]:
        m = grab(f"{S}/v1.5_{t}.eval.log", r"Ratios \(C-axis\): (\{.*\})", str)
        ratios = eval(m) if m else {}
        r[f"v1.5_{t}_respond"] = ratios.get("C_RESPOND")
        r[f"v1.5_{t}_resume"] = ratios.get("C_RESUME")
        st, ns, rs, nr = v15_timing(tag, t)
        r[f"v1.5_{t}_stop_s"], r[f"v1.5_{t}_resp_s"] = st, rs
    p = f"{S}/mib.score.log"  # the scorer prints its summary JSON; the scored file holds items only
    if os.path.exists(p):
        txt = open(p).read()
        try:
            m = json.loads(txt[txt.index("\n{") if not txt.startswith("{") else 0:txt.rindex("\n}") + 2])  # a WARNING line with braces may follow
            for k, v in (m.get("metrics") or {}).items():
                r[f"mib_{k}"] = v
            r["mib_latency_s"] = (m.get("latency") or {}).get("mean_s")
            r["mib_unscored"] = sum((m.get("unscored") or {}).values())
            r["mib_n_scored"] = m["n"] - r["mib_unscored"]
        except ValueError:
            r["mib_unscored"] = "unparsed log"
    return r


if __name__ == "__main__":
    rows = [row(t) for t in sys.argv[1:]]
    keys = list(dict.fromkeys(k for r in rows for k in r))
    w = max(map(len, keys))
    for k in keys:
        print(k.ljust(w), *[str(r.get(k)).rjust(12) for r in rows])
    out = os.path.join(ROOT, "runs/bench/scores/summary.json")
    json.dump(rows, open(out, "w"), indent=1)
