"""Who makes the timing decisions, how fast, and how many LLM calls each system needs.

python bench/efficiency.py rebut_v10 rebut_laya_distill_e2_ep1 "rebut_qwen:distill_e2_ep2" ...
Reads every sim.json of the tag (FDB tasks, MIB, debate). A timing decision is a sentence-end check (check_pass /
interject via check), a pause check (turn_pass / take_turn) or a yield check while the system talks
(decide_system, minus "quick" yields that need no model). Events carrying "p" were decided by the small model
(Laya or Qwen); in v10 runs every decision with a model call (ttft) is an LLM call. LLM calls = LLM decisions + replies/interjections the LLM writes after a
small-model "yes" (for v10 the decision call and the reply are the same call, so they are not counted twice).
"""
import glob, json, statistics, sys


def stats(tag):
    files = (glob.glob(f"runs/bench/fdb/*/{tag}/*/sim.json") + glob.glob(f"runs/bench/mib/*/{tag}/*/sim.json")
             + glob.glob(f"runs/debate/{tag}/*/sim.json"))
    small, llm_dec, llm_write, ms, llm_ms = 0, 0, 0, [], []
    small_run = not tag.startswith("rebut_v")  # rebut_laya* / rebut_qwen*: the small model decides
    for f in files:
        for e in json.load(open(f))["events"]:
            ev = e["ev"]
            is_dec = ev in ("check_pass", "turn_pass", "take_turn", "interject") or (
                ev == "decide_system" and not e.get("quick"))
            if not is_dec:
                continue
            if "p" in e:
                small += 1
                ms.append(e.get("laya_ms", 0.0))
                if ev in ("take_turn", "interject"):
                    llm_write += 1
            elif "ttft" not in e:  # no model at all (e.g. an overlap word dropped as ignored)
                continue
            elif small_run:  # small-model run: a forced reply (e.g. end of input), the LLM only writes it
                llm_write += ev in ("take_turn", "interject")
            else:
                llm_dec += 1
                llm_ms.append(1000 * e["ttft"])  # the LLM's decision time = its time to first token
    ms = sorted(x for x in ms if x > 0)  # 0 = served from the decision cache
    q = lambda a, p: a[min(len(a) - 1, int(p * len(a)))] if a else None
    return dict(tag=tag, sims=len(files), small_model_decisions=small, llm_decisions=llm_dec,
                llm_calls=llm_dec + llm_write, small_ms_median=round(statistics.median(ms), 1) if ms else None,
                small_ms_p95=round(q(ms, 0.95), 1) if ms else None,
                llm_decision_ms_median=round(statistics.median(llm_ms), 1) if llm_ms else None,
                llm_decision_ms_p95=round(q(sorted(llm_ms), 0.95), 1) if llm_ms else None)


if __name__ == "__main__":
    for t in sys.argv[1:]:
        print(json.dumps(stats(t)), flush=True)
