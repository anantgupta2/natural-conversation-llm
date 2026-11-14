"""Real-time full-duplex session (asyncio). User words arrive on a clock; the controller ticks on every word and on
pauses; actions run concurrently with the incoming stream. Every event is logged with its time in seconds from
the first word, so eval can compute floor-transfer offsets, cut-ins, stop latency and time to first response.

Timing model (speed=1.0 is real time; ALL reported evals use speed=1.0, since LLM/controller latency is real time
and a speed-up would multiply it on the simulated clock):
  user speaks at WPM words/min; a mid-thought pause lasts MID_PAUSE_S; a pause becomes visible to the controller
  after PAUSE_DETECT_S of silence and is then re-checked every PAUSE_POLL_S (controllers that only look at text
  answer from a cache, so re-checks are free for them). If nothing takes the turn within FALLBACK_S of the end
  of the utterance, the system takes it anyway with Tier 2 (logged as fallback).
The user stops talking when the system interjects (the rest of the utterance is not spoken) -- the multi-turn
evaluator then plays the user's answer to the clarifying question.
"""
import asyncio, time

WPM = 150
MID_PAUSE_S = 1.0
PAUSE_DETECT_S = 0.2
PAUSE_POLL_S = 0.1
FALLBACK_S = 2.0
SYSTEM_WPM = 180  # speaking rate of the system's own output in barge-in scenarios


class Clock:
    def __init__(self, speed=1.0):
        self.speed, self.t0 = speed, time.perf_counter()

    def now(self):
        return (time.perf_counter() - self.t0) * self.speed

    async def until(self, t):
        d = (t - self.now()) / self.speed
        if d > 0:
            await asyncio.sleep(d)


async def _consume(gen, log, clock, tag):
    """Drain a tier stream; log first-output and done times. Returns full text."""
    out, first = [], None
    async for delta in gen:
        if first is None:
            first = clock.now(); log.append(dict(t=first, ev="first_output", src=tag))
        out.append(delta)
    log.append(dict(t=clock.now(), ev="output_done", src=tag))
    return "".join(out)


async def run_user_turn(controller, tiers, history, words, mid_pause_after=None, speed=1.0, canned=None):
    """One user utterance against a controller. tiers: {"t1": tier, "t2": tier}; canned: fn(text)->str.
    Returns dict(log, outcome)."""
    clock, log = Clock(speed), []
    gap = 60.0 / WPM
    fed, interject_at, response_task, resp_meta = set(), None, None, {}
    ctl_ms = []

    async def respond(tier, text, clarify=False):
        log.append(dict(t=clock.now(), ev="respond", tier=tier, clarify=clarify))
        if tier == "t0":
            log.append(dict(t=clock.now(), ev="first_output", src="t0"))
            return canned(text) if canned else "Sure."
        return await _consume(tiers[tier].stream(history, text, clarify=clarify), log, clock, tier)

    async def at_pause(partial, t_pause_start, final):
        """Poll the controller while the user is silent. Returns the decision that took the turn, or None."""
        t = t_pause_start + PAUSE_DETECT_S
        limit = t_pause_start + (FALLBACK_S if final else MID_PAUSE_S)
        while t < limit:
            await clock.until(t)
            d = await controller.decide_user(history, partial, paused=True, pause_s=clock.now() - t_pause_start)
            ctl_ms.append(d["ms"])
            if d["action"] in ("take_turn", "interject"):
                return d
            if d["action"] == "backchannel":
                log.append(dict(t=clock.now(), ev="backchannel"))
            t = max(t + PAUSE_POLL_S, clock.now())
        return None

    t_word = 0.0
    for i, w in enumerate(words):
        await clock.until(t_word)
        partial = " ".join(words[:i + 1])
        log.append(dict(t=clock.now(), ev="word", i=i))
        d = await controller.decide_user(history, partial, paused=False, pause_s=0.0)
        ctl_ms.append(d["ms"])
        log.append(dict(t=clock.now(), ev="decide", i=i, action=d["action"], tier=d.get("tier")))
        if d["action"] == "backchannel":
            log.append(dict(t=clock.now(), ev="backchannel", i=i))
        elif d["action"] == "feed" and d.get("tier") in tiers and d["tier"] not in fed:
            fed.add(d["tier"])
            asyncio.create_task(tiers[d["tier"]].warm(history, partial))
            log.append(dict(t=clock.now(), ev="feed", i=i, tier=d["tier"]))
        elif d["action"] == "interject":
            interject_at = i
            log.append(dict(t=clock.now(), ev="interject", i=i))
            text = await respond("t1", partial, clarify=True)
            resp_meta = dict(kind="clarify", tier="t1", text=text, user_text=partial)
            break
        t_word = (i + 1) * gap
        if mid_pause_after is not None and i == mid_pause_after:
            t_ps = clock.now()
            d = await at_pause(partial, t_ps, final=False)
            if d is not None:  # cut the user off mid-thought
                log.append(dict(t=clock.now(), ev="false_cutin", i=i, action=d["action"]))
            t_word = t_ps + MID_PAUSE_S
    t_end = (len(words) - 1) * gap + gap if interject_at is None else None  # end of last word
    if interject_at is None:
        utter = " ".join(words)
        await clock.until(t_end)
        log.append(dict(t=clock.now(), ev="end_of_utterance"))
        d = await at_pause(utter, t_end, final=True)
        if d is None:
            log.append(dict(t=clock.now(), ev="fallback"))
            d = dict(action="take_turn", tier="t2")
        if d["action"] == "interject":
            interject_at = len(words)
            log.append(dict(t=clock.now(), ev="interject", i=len(words)))
            text = await respond("t1", utter, clarify=True)
            resp_meta = dict(kind="clarify", tier="t1", text=text, user_text=utter)
        else:
            tier = d.get("tier") or "t2"
            text = await respond(tier, utter)
            resp_meta = dict(kind="answer", tier=tier, text=text, user_text=utter)
    first = next((e["t"] for e in log if e["ev"] == "first_output"), None)
    outcome = dict(resp_meta, interject_at=interject_at, t_end=t_end, first_output=first,
                   ttfr=(first - t_end) if (first is not None and t_end is not None) else None,
                   fed=sorted(fed), n_backchannel=sum(e["ev"] == "backchannel" for e in log),
                   false_cutin=any(e["ev"] == "false_cutin" for e in log),
                   fallback=any(e["ev"] == "fallback" for e in log),
                   ctl_ms_mean=sum(ctl_ms) / max(1, len(ctl_ms)), ctl_ms_max=max(ctl_ms or [0]), n_ticks=len(ctl_ms))
    return dict(log=log, outcome=outcome)


async def run_bargein(controller, history, reply, cut_at, interruption, speed=1.0):
    """System is speaking `reply`; at `cut_at` the user says `interruption` word by word.
    Returns dict(action, stop_latency_s (yield only), log)."""
    clock, log = Clock(speed), []
    sw, uw = reply.split(), interruption.split()
    start = len(cut_at.split())
    t_user0 = start * 60.0 / SYSTEM_WPM
    await clock.until(t_user0)
    for j in range(len(uw)):
        await clock.until(t_user0 + j * 60.0 / WPM)
        said = " ".join(uw[:j + 1])
        sys_partial = " ".join(sw[:start])  # what the system had said when the user started (matches training states)
        d = await controller.decide_system(history, said, sys_partial)
        log.append(dict(t=clock.now(), ev="decide_system", j=j, action=d["action"], ms=d["ms"]))
        if d["action"] == "yield":
            return dict(action="yield", stop_latency_s=clock.now() - t_user0, words_heard=j + 1, log=log)
    return dict(action="continue", stop_latency_s=None, words_heard=len(uw), log=log)
