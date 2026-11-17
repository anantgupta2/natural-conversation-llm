"""Runtime controller wrappers: fine-tuned / zero-shot Laya, and an oracle that replays gold labels (ceiling).

All controllers expose:
  decide_user(history, partial, paused, pause_s=0.0) -> dict(action, tier, p_action, p_tier, ms)
  (pause_s = seconds of silence so far; text-only controllers ignore it, the silence baseline uses it)
  decide_system(history, user_text, system_partial) -> dict(action, p_action, ms)
"""
import asyncio, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from controller.laya_questions import USER_FLOOR, SYSTEM_FLOOR, Q_DONE, Q_REBUT, state_text  # noqa: E402

PAUSE = " [pause]"


class LayaController:
    """interject_threshold: interject iff p(interject) >= threshold, else argmax over the other actions.
    take_turn is only allowed at a pause (it is never gold elsewhere)."""

    def __init__(self, path="convaiinnovations/laya", device=None, interject_threshold=None, max_history_turns=4):
        self.tau = interject_threshold
        self.max_hist = max_history_turns
        self.lock = asyncio.Lock()  # one GPU, serialize calls; queueing delay counts toward latency
        self.cache = {}  # pause re-checks see the same state; answer them without another forward pass
        if path is None:  # a subclass that decides with another model (RebutQwenController)
            self.agent = None
            return
        import laya
        self.agent = laya.load(path, device=device) if device else laya.load(path)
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


# ---------------------------------------------------------------- rebuttal controller (v2, 2026-11-15)
# Laya decides WHEN (turn complete? is overlapping speech addressed to me?) with simple yes/no questions;
# the LLM decides WHETHER to cut in and WHAT to say at each point boundary (action "check", see bench/audio_sim.py).

Q_ADDRESSED = {"type": "noul",
               "instructions": "The assistant is speaking. Is the user's new speech a request for the assistant to stop or change what it is saying?",
               "criteria": {"false": "only a backchannel like 'mhm', 'yeah', 'ok', 'right', or speech to someone else, or background talk",
                            "true": "a correction, objection, new question or request directed at the assistant"}}
POINT_END = (".", "?", "!")


class RebutController(LayaController):
    """User floor: a word ending a sentence -> "check" (the LLM rebuts/corrects or passes). At a pause of
    turn_pause_s (q_pause_s after a question) -> one "turn_check" per pause (the LLM replies or passes).
    A plain statement followed by a short pause (turn_pause_s) only ends the turn if
    its words clearly hand over the floor; any end of turn is decided again at long_pause_s.
    System floor: yield iff zero-shot Laya says the overlapping speech is addressed to the assistant
    (p >= yield_tau). Zero-shot Laya separated barge-ins from 'mhm'/side talk on a hand check, but not
    complete vs. incomplete turns, so turn ends are left to the LLM."""

    def __init__(self, path="convaiinnovations/laya", yield_tau=0.15, turn_pause_s=0.8, long_pause_s=1.6,
                 q_pause_s=0.4, check_style="default", skip_after_interject=0, decide_temperature=None, drop_if_resumed=False, no_strict_after_interject=False,
                 yield_mode="laya", yield_prompt="v1", quick_yield_s=0.0, drop_ignored_overlap=False,
                 decider="llm", thresholds=None, **kw):
        super().__init__(path, **kw)
        # "laya": zero-shot Laya decides barge-in yield; "llm": the runner asks the LLM (bench/audio_sim.YIELD_PROMPT).
        # Laya yielded on ~85% of FDB v1.5 overlaps, backchannels and side talk included (11-15).
        self.yield_mode, self.yield_prompt = yield_mode, yield_prompt
        self.quick_yield_s = quick_yield_s  # non-backchannel speech this soon after our reply began -> yield, no LLM
        self.drop_ignored_overlap = drop_ignored_overlap  # overlap words we did not yield to are not part of the turn
        # decider "laya" (rebut_laya, 11-16): a fine-tuned Laya answers Q_REBUT / Q_DONE / Q_ADDRESSED at the points
        # where rebut_v10 asked the LLM; the LLM then only writes the interjection or reply (bench/audio_sim)
        self.decider = decider
        self.thresholds = dict({"rebut": 0.5, "done_short": 0.5, "done_long": 0.5, "addressed": 0.5}, **(thresholds or {}))
        self.no_strict_after_interject = no_strict_after_interject  # after a cut-in, only long pauses/questions end the turn
        self.drop_if_resumed = drop_if_resumed  # cancel a reply not yet playing when the user speaks again
        self.decide_temperature = decide_temperature  # LLM temperature for PASS/INTERRUPT and WAIT/REPLY (None: 0.7)
        self.skip_after_interject = skip_after_interject  # sentence-end checks skipped after an interjection
        self.check_style = check_style  # which mid-turn check prompt the runner uses (bench/audio_sim.CHECK_PROMPTS)
        self.yield_tau, self.turn_pause_s, self.long_pause_s, self.q_pause_s = yield_tau, turn_pause_s, long_pause_s, q_pause_s
        self._asked = set()  # (partial, stage) pairs already asked during this pause

    async def _ask(self, state, name, q):
        r, ms = await self._predict(state, {name: q})
        return r["answers"][name]["noul"], ms

    async def laya_rebut(self, history, partial):
        p, ms = await self._ask(state_text(history[-self.max_hist:], partial), "rebut", Q_REBUT)
        return p >= self.thresholds["rebut"], p, ms

    async def laya_done(self, history, partial, pause):
        """pause: "short" or "long" (as in the training rows)."""
        p, ms = await self._ask(state_text(history[-self.max_hist:], partial, pause=pause), "done", Q_DONE)
        return p >= self.thresholds["done_" + pause], p, ms

    async def laya_addressed(self, history, overlap, spoken):
        """history WITHOUT the reply being spoken; spoken = its words so far (as in the training rows)."""
        st = state_text(history[-self.max_hist:], overlap, floor="system", system_partial=spoken)
        p, ms = await self._ask(st, "addressed", Q_ADDRESSED)
        return p >= self.thresholds["addressed"], p, ms

    async def decide_user(self, history, partial, paused, pause_s=0.0):
        out = dict(tier="t2", p_action={}, p_tier={}, ms=0.0)
        if not paused:
            self._asked = set()
            return dict(out, action="check" if partial.rstrip().endswith(POINT_END) else "wait")
        # two stages: a short pause only ends the turn if the words clearly hand over the floor ("strict"); a long
        # pause asks whether the user is done at all ("normal"). A question goes straight to "normal".
        stages = ([(self.q_pause_s, "normal")] if partial.rstrip().endswith("?")
                  else [(self.turn_pause_s, "normal")] if self.long_pause_s is None  # rebut_v1: one stage
                  else [(self.turn_pause_s, "strict"), (self.long_pause_s, "normal")])
        for need, stage in reversed(stages):
            if pause_s >= need:
                if (partial, stage) not in self._asked:
                    self._asked.add((partial, stage))
                    return dict(out, action="turn_check", stage=stage)
                break
        return dict(out, action="wait")

    async def decide_system(self, history, user_text, system_partial):
        if self.yield_mode == "llm":
            return dict(action="yield_check", p_action={}, ms=0.0)
        st = state_text(history[-self.max_hist:], user_text, floor="system", system_partial=system_partial)
        r, ms = await self._predict(st, {"addressed": Q_ADDRESSED})
        p = r["answers"]["addressed"]["noul"]
        return dict(action="yield" if p >= self.yield_tau else "continue", p_action={"addressed": p}, ms=ms)


class RebutQwenController(RebutController):
    """rebut_laya with a bigger decision model (11-16, user: "try a bigger model than laya"): Qwen3-1.7B + a LoRA
    adapter trained on the same rows (controller/train_qwen_dec.py), served by the Tier-1 vLLM server under the name
    `lora_name` (slurm/serve_tiers.sbatch T1_EXTRA). Same three questions and state text as Laya, rendered by
    controller.laya_questions.qwen_messages; p(yes) = softmax over the Yes/No logprobs of the first answer token."""

    def __init__(self, lora_name="dec", **kw):
        super().__init__(None, decider="laya", **kw)
        from openai import AsyncOpenAI
        url = os.environ.get("CONVAI_T1_URL")
        self.client = AsyncOpenAI(base_url=url, api_key="EMPTY", timeout=60) if url else None
        self.lora_name = lora_name

    async def _ask(self, state, name, q):
        import math
        from controller.laya_questions import qwen_messages
        key = (state, name)
        if key in self.cache:
            return self.cache[key], 0.0
        t = time.perf_counter()
        r = await self.client.chat.completions.create(
            model=self.lora_name, messages=qwen_messages(state, q), max_tokens=1, temperature=0.0, logprobs=True,
            top_logprobs=20, extra_body={"chat_template_kwargs": {"enable_thinking": False}})
        ms = 1000 * (time.perf_counter() - t)
        # exact tokens, as in training (token ids of "Yes"/"No"). Never key by token.strip(): a lower-ranked " No"
        # later in the top-20 list overwrote the real "No" and turned p(yes)=0.01 into 0.98 (11-16 bug, runs redone)
        top = {}
        for x in r.choices[0].logprobs.content[0].top_logprobs:
            top.setdefault(x.token, x.logprob)
        ly, ln = top.get("Yes", -1e9), top.get("No", -1e9)
        m = max(ly, ln)
        p = math.exp(ly - m) / (math.exp(ly - m) + math.exp(ln - m))
        if len(self.cache) > 50000:
            self.cache.clear()
        self.cache[key] = p
        return p, ms
