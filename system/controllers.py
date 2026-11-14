"""Runtime controller wrappers: fine-tuned / zero-shot Laya, and an oracle that replays gold labels (ceiling).

All controllers expose:
  decide_user(history, partial, paused, pause_s=0.0) -> dict(action, tier, p_action, p_tier, ms)
  (pause_s = seconds of silence so far; text-only controllers ignore it, the silence baseline uses it)
  decide_system(history, user_text, system_partial) -> dict(action, p_action, ms)
"""
import asyncio, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from controller.laya_questions import USER_FLOOR, SYSTEM_FLOOR, state_text  # noqa: E402

PAUSE = " [pause]"


class LayaController:
    """interject_threshold: interject iff p(interject) >= threshold, else argmax over the other actions.
    take_turn is only allowed at a pause (it is never gold elsewhere)."""

    def __init__(self, path="convaiinnovations/laya", device=None, interject_threshold=None, max_history_turns=4):
        import laya
        self.agent = laya.load(path, device=device) if device else laya.load(path)
        self.tau = interject_threshold
        self.max_hist = max_history_turns
        self.lock = asyncio.Lock()  # one GPU, serialize calls; queueing delay counts toward latency
        self.cache = {}  # pause re-checks see the same state; answer them without another forward pass
        for _ in range(3):  # warm-up: the first calls compile/allocate (21.8 s seen on 11-14); keep them off the clock
            self.agent.predict(state_text([], "hello there"), USER_FLOOR)
            self.agent.predict(state_text([], "mhm", floor="system", system_partial="Sure"), SYSTEM_FLOOR)

    def _pick(self, probs, paused):
        p = dict(probs)
        if not paused:
            p.pop("take_turn", None)
        if self.tau is not None and "interject" in p:
            if p["interject"] >= self.tau:
                return "interject"
            p.pop("interject")
        return max(p, key=p.get)

    async def _predict(self, state, questions):
        key = (state, tuple(questions))
        if key in self.cache:
            return self.cache[key], 0.0
        t = time.perf_counter()
        async with self.lock:
            r = await asyncio.to_thread(self.agent.predict, state, questions)
        if len(self.cache) > 50000:
            self.cache.clear()
        self.cache[key] = r
        return r, 1000 * (time.perf_counter() - t)

    async def decide_user(self, history, partial, paused, pause_s=0.0):
        st = state_text(history[-self.max_hist:], partial + (PAUSE if paused else ""))
        r, ms = await self._predict(st, USER_FLOOR)
        a, t = r["answers"]["action"], r["answers"]["tier"]
        return dict(action=self._pick(a["probabilities"], paused), tier=t["choice"],
                    p_action=a["probabilities"], p_tier=t["probabilities"], ms=ms)

    async def decide_system(self, history, user_text, system_partial):
        st = state_text(history[-self.max_hist:], user_text, floor="system", system_partial=system_partial)
        r, ms = await self._predict(st, SYSTEM_FLOOR)
        a = r["answers"]["action"]
        return dict(action=a["choice"], p_action=a["probabilities"], ms=ms)


class OracleController:
    """Gold labels looked up by exact state text (from data/splits/*.jsonl). Unknown states -> wait / continue.
    Gives the ceiling for the runtime metrics with a perfect controller and zero controller latency."""

    def __init__(self, rows, max_history_turns=4):
        self.gold = {r["state"]: r["expected"] for r in rows}
        self.max_hist = max_history_turns

    async def decide_user(self, history, partial, paused, pause_s=0.0):
        g = self.gold.get(state_text(history[-self.max_hist:], partial + (PAUSE if paused else "")), {})
        default = "take_turn" if paused else "wait"
        return dict(action=g.get("action", default), tier=g.get("tier", "t2"), p_action={}, p_tier={}, ms=0.0)

    async def decide_system(self, history, user_text, system_partial):
        st = state_text(history[-self.max_hist:], user_text, floor="system", system_partial=system_partial)
        return dict(action=self.gold.get(st, {}).get("action", "continue"), p_action={}, ms=0.0)


class SilenceController:
    """Half-duplex baseline: never interjects, feeds or backchannels; takes the turn after `timeout_s` of silence,
    always with Tier 2. Barge-in: hard stop on any user speech (the usual VAD rule)."""

    def __init__(self, timeout_s=0.7):
        self.timeout_s = timeout_s

    async def decide_user(self, history, partial, paused, pause_s=0.0):
        act = "take_turn" if paused and pause_s >= self.timeout_s else "wait"
        return dict(action=act, tier="t2", p_action={}, p_tier={}, ms=0.0)

    async def decide_system(self, history, user_text, system_partial):
        return dict(action="yield", p_action={}, ms=0.0)
