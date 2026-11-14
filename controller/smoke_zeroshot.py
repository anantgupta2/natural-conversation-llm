"""Phase 0 smoke: zero-shot Laya on hand-written prefixes; prints choices, probabilities and latency."""
import sys, time, statistics, json
sys.path.insert(0, __file__.rsplit("/controller/", 1)[0])
import laya
from controller.laya_questions import USER_FLOOR, SYSTEM_FLOOR, state_text

USER = [
    ("hi", "take_turn", "t0"), ("thanks so much", "take_turn", "t0"),
    ("can you", "wait", None), ("plot the accuracy of", "wait", None),
    ("plot the accuracy of the model on the dataset", "interject", "t2"),
    ("plot the accuracy of ResNet-50 on CIFAR-10 over training epochs", "take_turn", "t2"),
    ("book me a flight to Portland", "interject", "t1"),
    ("book me a flight to Portland, Oregon on Friday the 20th, morning", "take_turn", "t2"),
    ("so I was thinking about the trip next month and", "backchannel", None),
    ("write a python function that parses a CSV file and", "feed", "t2"),
    ("send it to him", "interject", "t1"),
    ("what's the capital of France", "take_turn", "t1"),
    ("summarize the report", "interject", "t2"),
    ("summarize the Q3 sales report I uploaded in three bullet points", "take_turn", "t2"),
    ("ok", "take_turn", "t0"),
]
SYSTEM = [("mhm", "continue"), ("right", "continue"), ("wait, no, I meant Portland Maine", "yield"),
          ("stop", "yield"), ("ok go on", "continue")]

agent = laya.load("convaiinnovations/laya")
lat, hits = [], {"action": 0, "tier": 0, "n_tier": 0, "sys": 0}
for partial, gold_a, gold_t in USER:
    t = time.perf_counter(); r = agent.predict(state_text([], partial), USER_FLOOR); lat.append(1000 * (time.perf_counter() - t))
    a = r["answers"]["action"]; tr = r["answers"]["tier"]
    hits["action"] += a["choice"] == gold_a
    if gold_t: hits["n_tier"] += 1; hits["tier"] += tr["choice"] == gold_t
    print(f"{partial[:55]:55s} gold={gold_a:10s} pred={a['choice']:10s} p={max(a['probabilities'].values()):.2f} tier={tr['choice']}")
for said, gold in SYSTEM:
    st = state_text([("user", "book me a flight to Portland")], said, floor="system", system_partial="Sure, I found three flights to Portland, Oregon, the first")
    t = time.perf_counter(); r = agent.predict(st, SYSTEM_FLOOR); lat.append(1000 * (time.perf_counter() - t))
    hits["sys"] += r["answers"]["action"]["choice"] == gold
    print(f"[sys floor] {said:40s} gold={gold:8s} pred={r['answers']['action']['choice']}")
print(json.dumps({"action_acc": hits["action"] / len(USER), "tier_acc": hits["tier"] / hits["n_tier"],
                  "sys_acc": hits["sys"] / len(SYSTEM), "lat_ms_median": statistics.median(lat[1:]),
                  "lat_ms_max": max(lat[1:]), "device": str(getattr(agent, "device", "?"))}))
