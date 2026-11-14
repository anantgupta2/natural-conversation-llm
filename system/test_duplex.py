"""Offline runtime tests: oracle + silence controllers with fake tiers, sped up 20x. No GPU, no server."""
import asyncio, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "data"))
import label_prefixes as L
from system.controllers import OracleController, SilenceController
from system.duplex import run_user_turn, run_bargein
from system.tiers import FakeTier, canned

AMB = dict(kind="ambiguous", history=[], request="book me a flight to Portland on Friday morning",
           ambiguity_span="Portland", control="book me a flight to Portland, Maine on Friday morning, and pick a window seat", tier="t2")
END = dict(kind="endturn", request="I need a flight to um Denver on Friday", pause_after="I need a flight to um", tier="t2")
HI = dict(kind="simple", history=[], request="hey good morning", tier="t0")
BI = dict(kind="bargein", request="find flights", reply="Sure, the first flight leaves at nine and the second at noon",
          cut_at="Sure, the first", interruptions=[{"text": "mhm", "label": "continue"}, {"text": "no wait, Maine", "label": "yield"}])
rows = []
for it in (AMB, END, HI, BI):
    rows += L.rows_for_item(it)[0]
S = 20.0  # sim speed-up; fake tier delays are real time, so divide them by S to mean 0.05 / 0.3 simulated s
tiers = {"t1": FakeTier("t1", ttft=0.05 / S, per_tok=0.01 / S), "t2": FakeTier("t2", ttft=0.3 / S, per_tok=0.01 / S)}


async def main():
    oracle, silence = OracleController(rows), SilenceController()
    r = await run_user_turn(oracle, tiers, [], AMB["request"].split(), speed=S, canned=canned)
    o = r["outcome"]; assert o["kind"] == "clarify" and o["interject_at"] == 6, o; print("amb  ", {k: o[k] for k in ("kind", "interject_at", "text")})
    r = await run_user_turn(oracle, tiers, [], AMB["control"].split(), speed=S, canned=canned)
    o = r["outcome"]; assert o["kind"] == "answer" and o["tier"] == "t2" and o["fed"] == ["t2"] and not o["fallback"], o
    assert 0.1 < o["ttfr"] < 1.0, o["ttfr"]; print("ctl  ", {k: o[k] for k in ("kind", "tier", "fed", "ttfr", "n_backchannel")})
    w = END["request"].split(); p = len(END["pause_after"].split()) - 1
    r = await run_user_turn(oracle, tiers, [], w, mid_pause_after=p, speed=S, canned=canned)
    assert not r["outcome"]["false_cutin"]; print("end  oracle false_cutin", r["outcome"]["false_cutin"], "ttfr", round(r["outcome"]["ttfr"], 2))
    r = await run_user_turn(silence, tiers, [], w, mid_pause_after=p, speed=S, canned=canned)
    assert r["outcome"]["false_cutin"] and r["outcome"]["ttfr"] > 0.7; print("end  silence false_cutin", r["outcome"]["false_cutin"], "ttfr", round(r["outcome"]["ttfr"], 2))
    r = await run_user_turn(oracle, tiers, [], HI["request"].split(), speed=S, canned=canned)
    assert r["outcome"]["tier"] == "t0" and r["outcome"]["ttfr"] < 0.5; print("hi   ", r["outcome"]["text"], round(r["outcome"]["ttfr"], 2))
    for x, want in ((BI["interruptions"][0], "continue"), (BI["interruptions"][1], "yield")):
        b = await run_bargein(oracle, [("user", BI["request"])], BI["reply"], BI["cut_at"], x["text"], speed=S)
        print("barge", x["text"], b["action"], b["stop_latency_s"])
    print("ALL OK")

asyncio.run(main())
