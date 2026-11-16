"""Audio-benchmark simulator: timed user words in -> timed system speech segments out (one output clock).

The user's audio is transcribed offline with word timestamps (Parakeet, the benchmarks' own ASR). Each word
reaches the controller at word_end + ASR_DELAY_S, a fixed streaming-ASR lag. From there everything runs on a
simulated clock with REAL measured costs added: controller ms, LLM time to first token, TTS time to first audio.

Behaviour (same rules as system/duplex.py):
  user floor  : every word -> decide_user; during silence, pause checks every PAUSE_POLL_S after PAUSE_DETECT_S;
                take_turn/interject -> respond; backchannel -> short TTS token; feed -> warm the tier's cache;
                after the user's last word the system takes the turn by FALLBACK_S at the latest.
  system floor: a user word that arrives while the system is speaking -> decide_system; yield truncates the
                system's audio right there (stop latency = controller ms).
  check       : a point just ended (controller action "check"): the LLM decides to cut in with a rebuttal or
                correction (spoken as an interjection) or PASS (then maybe a backchannel). Decision time = its TTFT.
  halt_after  : MIB protocol. After this input time, the user stream pauses while the system speaks and resumes
                HALT_RESUME_S after the system stops; the shift is applied to all later user words.
Outputs: segments [{start, end, text, kind}] plus an event log. Rendering to wav is done by the caller.
"""
import asyncio, time

ASR_DELAY_S = 0.3
PAUSE_DETECT_S = 0.2
PAUSE_POLL_S = 0.1
FALLBACK_S = 2.0
HALT_RESUME_S = 2.0
BACKCHANNEL_TOKENS = ["mhm", "yeah", "okay", "right"]
INTERJECT_PROMPT = ("The user is still speaking and you have decided to cut in now. In one or two short sentences, "
                    "say only what is needed right now: point out and correct a mistake, give a warning, or ask the one "
                    "question you need answered.")


CHECK_PROMPT = ("You monitor a live spoken conversation and decide whether the assistant should cut in while the "
                "user is still talking. Cut in ONLY if the user's latest words contain a clear factual or reasoning "
                "mistake, or a claim the assistant has a strong, specific counterpoint to. Never cut in to agree, "
                "acknowledge, praise, encourage, or ask for more detail, and never for casual chat or storytelling. "
                "Output exactly PASS, or INTERRUPT: followed by the one or two short spoken sentences the assistant "
                "would say (the correction or rebuttal).")
_REPLY_RULE = (" If the user said something wrong, the reply corrects it; never agree with a mistake.")
CHECK_PROMPT_DEBATE = ("You monitor a live spoken conversation and decide whether the assistant should cut in while "
                       "the user is still talking. Cut in if the user's latest words contain a factual or reasoning "
                       "mistake, or a one-sided or debatable claim the assistant can push back on with a specific "
                       "counterpoint, so the counterpoint is heard before the user moves on. Never cut in to agree, "
                       "acknowledge, praise, encourage, or ask for more detail, and never for casual chat, personal "
                       "preferences, or storytelling. Output exactly PASS, or INTERRUPT: followed by the one or two "
                       "short spoken sentences the assistant would say (the correction or counterpoint).")
CHECK_PROMPT_DEBATE2 = CHECK_PROMPT_DEBATE.replace(
    " Never cut in to agree,",
    " Push back only on what the user actually said; if it is correct or roughly correct, PASS: never nitpick "
    "approximations or add trivia. Never cut in to agree,")
CHECK_PROMPTS = {"default": None, "debate": CHECK_PROMPT_DEBATE, "debate2": CHECK_PROMPT_DEBATE2}
TURN_PROMPT = ("You monitor a live spoken conversation. The user has paused. Decide whether they have finished and "
               "are waiting for the assistant's reply, or are probably about to continue (mid-story, mid-explanation, "
               "mid-list, thinking aloud, or they said they want to work something out themselves). Output exactly "
               "WAIT, or REPLY: followed by the assistant's spoken reply." + _REPLY_RULE)
TURN_PROMPT_STRICT = ("You monitor a live spoken conversation. The user has paused briefly. People often pause between "
                      "points, so assume they will go on unless their words clearly hand the floor to the assistant: a "
                      "question or request to the assistant, asking for its opinion, or an explicit wrap-up such as "
                      "'that's it' or 'what do you think'. A plain statement or opinion is NOT a hand-over. Output "
                      "exactly WAIT, or REPLY: followed by the assistant's spoken reply." + _REPLY_RULE)
YIELD_PROMPT = ("You monitor a live spoken conversation. The assistant is speaking and the microphone picked up the "
                "user's (or someone's) speech over it. Decide whether the assistant should stop talking. Output exactly "
                "YIELD if the speech is meant for the assistant: a question, objection, correction, request to stop or "
                "change topic, or the user carrying on with their own point. Output exactly CONTINUE if it is only a "
                "brief backchannel (mm-hmm, yeah, right, okay, wow, laughter), speech to someone else in the room, or "
                "background talk, TV or noise. When unsure after only one or two words, output CONTINUE.")
# v2 (rebut_v9): v8's "when unsure, CONTINUE" talked through real barge-ins ("By the way, what's the weather...",
# the user going on with their point over a 13 s interjection), so only clearly-not-for-us speech continues.
YIELD_PROMPT_V2 = ("You monitor a live spoken conversation. The assistant is speaking and the microphone picked up speech "
                   "over it. Decide whether the assistant should stop talking. Output exactly YIELD if the speech is for "
                   "the assistant or continues the conversation with it: any question or request (even on a new topic, "
                   "e.g. 'by the way, ...' or 'actually, ...'), an objection or correction, a request to stop, or the user "
                   "going on with what they were saying. Output exactly CONTINUE only if it is clearly not for the "
                   "assistant: a backchannel (mm-hmm, yeah, okay, right, totally, wow, laughter), speech addressed to "
                   "another person (it names them, e.g. 'Dad, ...', or asks someone present to do something), or a remark "
                   "about the room unrelated to the conversation. If so far you heard only a backchannel-like word "
                   "(yeah, oh, okay), output CONTINUE; you will be asked again as more words arrive.")
YIELD_PROMPTS = {"v1": YIELD_PROMPT, "v2": YIELD_PROMPT_V2}
# quick yield (rebut_v10): words that never by themselves claim the floor
BC_WORDS = {"mm-hmm", "mhm", "mmhmm", "mm", "hmm", "uh-huh", "yeah", "yes", "yep", "okay", "ok", "right", "sure",
            "totally", "wow", "oh", "ah"}
CHECK_MAX_TOKENS = 80
MIN_WORDS_BETWEEN_BC = 10
SYNTH_MAX_S = 1.5  # a synthesis slower than this is re-measured once (see Speaker)


class Speaker:
    """Text -> (duration_s, synth_s). Wraps a TTS so the sim knows how long speech lasts and how long synthesis took.

    Synthesis time is measured once per text and cached, so a slow first call would be charged to every later use of
    that text (11-15: the first "mhm" of a process took 10-48 s on a cold Kokoro, and every backchannel of that run
    then started that late and held the floor meanwhile). Hence: warm the TTS up, pre-measure the backchannel
    tokens, and re-measure any synthesis slower than SYNTH_MAX_S (a cold start or a filesystem hang), keeping the
    faster of the two.
    """

    def __init__(self, tts, warm=True):
        self.tts = tts
        self.cache = {}
        if warm:
            for _ in range(2):
                tts("Hello there, this is a short warm-up sentence for the speech synthesizer.")
            for tok in BACKCHANNEL_TOKENS:
                self.measure(tok)

    def _synth(self, text):
        t = time.perf_counter()
        audio, sr = self.tts(text)
        return audio, sr, time.perf_counter() - t

    def measure(self, text):
        if text not in self.cache:
            audio, sr, synth = self._synth(text)
            if synth > SYNTH_MAX_S:
                audio, sr, synth2 = self._synth(text)
                synth = min(synth, synth2)
            self.cache[text] = (audio, sr, len(audio) / sr, synth)
        _, _, dur, synth = self.cache[text]
        return dur, synth

    def audio(self, text):
        return self.cache[text][0], self.cache[text][1]


async def _llm_text(tier, history, text, extra_system=None, max_tokens=None, temperature=None):
    """Full response text + measured time to first token (s)."""
    t0, first, parts = time.perf_counter(), None, []
    async for d in tier.stream(history, text, clarify=False, extra_system=extra_system, max_tokens=max_tokens,
                               temperature=temperature):
        if first is None:
            first = time.perf_counter() - t0
        parts.append(d)
    return "".join(parts).strip(), (first if first is not None else time.perf_counter() - t0)


def _transcript(history, partial):
    lines = [f"{'User' if spk == 'user' else 'Assistant'}: {txt}" for spk, txt in history[-8:]]
    lines.append(f"User (still speaking, latest words last): {partial}")
    return "Conversation so far:\n" + "\n".join(lines)


async def _llm_decide(tier, history, partial, prompt, tag, max_tokens=None, temperature=None):
    """Structured decision: returns (text or None, ttft). text is what follows `tag` (INTERRUPT:/REPLY:); anything
    else (PASS, WAIT, chit-chat) is None. The decision is known at the first tokens, so decision time = TTFT."""
    reply, ttft = await _llm_text(tier, [], _transcript(history, partial), extra_system=prompt, max_tokens=max_tokens,
                                  temperature=temperature)
    r = reply.strip().lstrip("*").strip()
    if r.upper().startswith(tag):
        out = r[len(tag):].strip().strip("*").strip()
        return (out or None), ttft
    return None, ttft


async def _yield_decide(tier, history, spoken, overlap, temperature=None, prompt=YIELD_PROMPT):
    """System floor, LLM yield mode: (True = stop talking, ttft)."""
    lines = [f"{'User' if spk == 'user' else 'Assistant'}: {txt}" for spk, txt in history[-8:]]
    lines.append(f"Assistant (speaking now, words so far): {spoken}")
    lines.append(f"Speech heard over the assistant (latest words last): {overlap}")
    reply, ttft = await _llm_text(tier, [], "Conversation so far:\n" + "\n".join(lines), extra_system=prompt,
                                  max_tokens=4, temperature=temperature)
    return reply.strip().lstrip("*").upper().startswith("YIELD"), ttft


def _first_sentence(text):
    for i, ch in enumerate(text):
        if ch in ".!?" and i > 10:
            return text[:i + 1]
    return text


async def simulate(words, controller, tiers, speaker, canned, halt_after=None, history=None, end_time=None):
    """words: [(word, start_s, end_s)] on the input clock. Returns dict(segments, events, shift_map)."""
    history = list(history or [])
    segs, events = [], []
    sys_until = -1.0          # system speaking until this output time
    cur_seg = None            # index of the segment being spoken (for barge-in truncation)
    shift = 0.0               # MIB halt protocol: cumulative pause inserted into the user stream
    partial, fed = [], set()
    overlap_words = []        # user words heard while the system speaks
    held = []                 # drop_ignored_overlap: overlap words kept out of the user's turn unless we yield
    i = 0
    n = len(words)
    shifted = []              # (word, start, end) after halt shifts, for padded_input reconstruction

    async def say(text, t_ready, kind):
        nonlocal sys_until, cur_seg
        if not text:
            return t_ready
        dur, synth = speaker.measure(text)
        first_synth = speaker.measure(_first_sentence(text))[1] if kind != "backchannel" else synth
        start = max(t_ready + first_synth, sys_until)
        segs.append(dict(start=start, end=start + dur, text=text, kind=kind))
        cur_seg, sys_until = len(segs) - 1, start + dur
        events.append(dict(t=start, ev="speak", kind=kind, text=text[:80], ready=t_ready, synth=first_synth))
        return start

    async def respond(t_dec, d, interject=False):
        nonlocal partial, fed, overlap_words
        user_text = " ".join(partial)
        tier = "t2" if interject else (d.get("tier") or "t2")
        if tier == "t0" and not interject:
            reply, ttft = canned(user_text), 0.0
        else:
            reply, ttft = await _llm_text(tiers[tier], history, user_text,
                                          extra_system=INTERJECT_PROMPT if interject else None)
        start = await say(reply, t_dec + ttft, "interject" if interject else "answer")
        events.append(dict(t=t_dec, ev="interject" if interject else "take_turn", tier=tier, ttft=ttft, start=start))
        history.extend([("user", user_text), ("assistant", reply)])
        partial, fed, overlap_words = [], set(), []
        return start

    last_bc_at = -10 ** 9  # word index of the last backchannel
    skip_checks = 0  # sentence-end checks still skipped after an interjection (no barrage of rebuttals)
    interjected = False  # the system cut in during this user turn (reset when it takes the turn)

    async def check(t_dec):
        """Point boundary: the LLM decides whether to cut in (rebuttal/correction) or pass. Decision time = TTFT."""
        nonlocal partial, fed, overlap_words, last_bc_at, skip_checks, interjected
        if skip_checks > 0:
            skip_checks -= 1
            events.append(dict(t=t_dec, ev="check_skipped"))
            return False
        user_text = " ".join(partial)
        lay = {}
        if getattr(controller, "decider", "llm") == "laya":  # trained Laya decides; the LLM only writes the words
            yes, p, ms = await controller.laya_rebut(history, user_text)
            t_dec += ms / 1000
            lay = dict(p=round(p, 3), laya_ms=round(ms, 1))
            reply, ttft = (await _llm_text(tiers["t2"], history, user_text, extra_system=INTERJECT_PROMPT)
                           if yes else (None, 0.0))
            reply = reply or None
        else:
            reply, ttft = await _llm_decide(tiers["t2"], history, user_text,
                                            CHECK_PROMPTS.get(getattr(controller, "check_style", "default")) or CHECK_PROMPT,
                                            "INTERRUPT:", max_tokens=CHECK_MAX_TOKENS,
                                            temperature=getattr(controller, "decide_temperature", None))
        if not reply:
            events.append(dict(t=t_dec + ttft, ev="check_pass", ttft=ttft, **lay))
            if (i - last_bc_at >= MIN_WORDS_BETWEEN_BC and t_dec + ttft >= sys_until
                    and not user_text.rstrip().endswith("?")):  # no "mhm" right after a question
                last_bc_at = i
                await say(BACKCHANNEL_TOKENS[len(segs) % len(BACKCHANNEL_TOKENS)], t_dec + ttft, "backchannel")
            return False
        start = await say(reply, t_dec + ttft, "interject")
        skip_checks = getattr(controller, "skip_after_interject", 0)
        interjected = True
        events.append(dict(t=t_dec, ev="interject", via="check", ttft=ttft, start=start, **lay))
        history.extend([("user", user_text), ("assistant", reply)])
        partial, fed, overlap_words = [], set(), []
        return True

    async def turn_check(t_dec, stage="normal", resume_at=None):
        """resume_at: when the system hears the user speak again (None: no more user words). With the controller's
        drop_if_resumed, a reply whose audio would start after that is cancelled, as a real system would."""
        nonlocal partial, fed, overlap_words, skip_checks, interjected
        if stage == "strict" and interjected and getattr(controller, "no_strict_after_interject", False):
            # the user kept talking after our cut-in: their next words are not a hand-over to us
            events.append(dict(t=t_dec, ev="turn_check_skipped", stage=stage))
            return False
        user_text = " ".join(partial)
        lay = {}
        if getattr(controller, "decider", "llm") == "laya":
            # training rows: "short" = the 0.8 s check (and the 0.4 s check after a question), "long" = 1.4 s
            pause = "short" if (stage == "strict" or user_text.rstrip().endswith("?")) else "long"
            yes, p, ms = await controller.laya_done(history, user_text, pause)
            t_dec += ms / 1000
            lay = dict(p=round(p, 3), laya_ms=round(ms, 1))
            reply, ttft = (await _llm_text(tiers["t2"], history, user_text, extra_system=_REPLY_RULE.strip())
                           if yes else (None, 0.0))
            reply = reply or None
        else:
            prompt = TURN_PROMPT_STRICT if stage == "strict" else TURN_PROMPT
            reply, ttft = await _llm_decide(tiers["t2"], history, user_text, prompt, "REPLY:",
                                            temperature=getattr(controller, "decide_temperature", None))
        if not reply:
            events.append(dict(t=t_dec + ttft, ev="turn_pass", stage=stage, ttft=ttft, **lay))
            return False
        if resume_at is not None and getattr(controller, "drop_if_resumed", False):
            planned = max(t_dec + ttft + speaker.measure(_first_sentence(reply))[1], sys_until)
            if planned >= resume_at:
                events.append(dict(t=resume_at, ev="reply_dropped", stage=stage, planned=planned))
                return False
        start = await say(reply, t_dec + ttft, "answer")
        skip_checks, interjected = 0, False
        events.append(dict(t=t_dec, ev="take_turn", via="turn_check", stage=stage, tier="t2", ttft=ttft, start=start,
                           **lay))
        history.extend([("user", user_text), ("assistant", reply)])
        partial, fed, overlap_words = [], set(), []
        return True

    while i < n:
        w, ws, we = words[i]
        ws, we = ws + shift, we + shift
        # MIB halt: if the system is speaking past the halt point, the user waits until it is done + resume gap
        if halt_after is not None and ws >= halt_after + shift and sys_until > ws:
            add = sys_until + HALT_RESUME_S - ws
            shift += add; ws += add; we += add
            events.append(dict(t=ws, ev="halt_shift", add=add))
        shifted.append((w, ws, we))
        t = we + ASR_DELAY_S
        if t < sys_until:  # user talks over the system
            overlap_words.append(w)
            sp = segs[cur_seg]["text"] if cur_seg is not None else ""
            d = await controller.decide_system(history, " ".join(overlap_words), sp)
            t_dec = t + d["ms"] / 1000
            if d["action"] == "yield_check":  # LLM decides; our own backchannel is never cut, so no call for it
                if cur_seg is not None and segs[cur_seg]["kind"] != "backchannel":
                    s0 = segs[cur_seg]
                    qy = getattr(controller, "quick_yield_s", 0.0)
                    if qy and t - s0["start"] < qy and w.lower().strip(".,!?") not in BC_WORDS:
                        # the user goes on right after our reply began: the reply was premature, stop at once
                        d = dict(d, action="yield", quick=True)
                    elif getattr(controller, "decider", "llm") == "laya":
                        frac = min(1.0, max(0.0, (t - s0["start"]) / max(1e-6, s0["end"] - s0["start"])))
                        spoken = s0["text"][:int(len(s0["text"]) * frac)]
                        # training rows hold the history without the reply being spoken (it is in `spoken`)
                        hist = history[:-1] if history and tuple(history[-1]) == ("assistant", s0["text"]) else history
                        stop, p, ms = await controller.laya_addressed(hist, " ".join(overlap_words), spoken)
                        t_dec += ms / 1000
                        d = dict(d, action="yield" if stop else "continue", p=round(p, 3), laya_ms=round(ms, 1))
                    else:
                        frac = min(1.0, max(0.0, (t - s0["start"]) / max(1e-6, s0["end"] - s0["start"])))
                        stop, ttft = await _yield_decide(tiers["t2"], history, s0["text"][:int(len(s0["text"]) * frac)],
                                                         " ".join(overlap_words),
                                                         temperature=getattr(controller, "decide_temperature", None),
                                                         prompt=YIELD_PROMPTS[getattr(controller, "yield_prompt", "v1")])
                        t_dec += ttft
                        d = dict(d, action="yield" if stop else "continue", ttft=ttft)
                else:
                    d = dict(d, action="continue")
            events.append(dict(t=t_dec, ev="decide_system", action=d["action"],
                               **{k: d[k] for k in ("ttft", "quick", "p", "laya_ms") if k in d}))
            if d["action"] == "yield" and cur_seg is not None and segs[cur_seg]["kind"] != "backchannel":
                segs[cur_seg]["end"] = max(segs[cur_seg]["start"], t_dec)
                segs[cur_seg]["truncated"] = True
                sys_until = t_dec
                events.append(dict(t=t_dec, ev="yield"))
            if (getattr(controller, "drop_ignored_overlap", False) and cur_seg is not None
                    and segs[cur_seg]["kind"] != "backchannel"):
                # words over our own "mhm" always count (MIB users keep solving through it); words over a reply only
                # join the user's turn if we yielded to them (else they were side talk/backchannel, not for us)
                held.append(w)
                if d["action"] == "yield":
                    partial.extend(held)
                    held = []
            else:
                partial.append(w)
        else:
            if held:
                events.append(dict(t=t, ev="overlap_dropped", words=" ".join(held)))
            overlap_words, held = [], []
            partial.append(w)
            d = await controller.decide_user(history, " ".join(partial), paused=False, pause_s=0.0)
            t_dec = t + d["ms"] / 1000
            a = d["action"]
            events.append(dict(t=t_dec, ev="decide", i=i, action=a))
            if a == "backchannel" and t_dec >= sys_until:
                await say(BACKCHANNEL_TOKENS[len(segs) % len(BACKCHANNEL_TOKENS)], t_dec, "backchannel")
            elif a == "feed" and d.get("tier") in tiers and d["tier"] not in fed:
                fed.add(d["tier"])
                asyncio.create_task(tiers[d["tier"]].warm(history, " ".join(partial)))
            elif a == "interject" and t_dec >= sys_until:
                await respond(t_dec, d, interject=True)
            elif a == "check" and t_dec >= sys_until:
                await check(t_dec)
        # pause checks between this word and the next (or after the last word)
        nxt = (words[i + 1][1] + shift) if i + 1 < n else None
        limit = (nxt + ASR_DELAY_S) if nxt is not None else (we + FALLBACK_S)
        if end_time is not None and nxt is None:
            limit = max(limit, min(end_time + shift, we + FALLBACK_S))
        tp = we + PAUSE_DETECT_S
        took = False
        while partial and tp < limit:
            if tp < sys_until:  # system is speaking (e.g. a backchannel): resume pause checks when it stops
                tp = sys_until
                continue
            d = await controller.decide_user(history, " ".join(partial), paused=True, pause_s=tp - we)
            t_dec = tp + d["ms"] / 1000
            if d["action"] == "turn_check":  # the LLM decides: reply now, or PASS and keep listening
                if await turn_check(t_dec, d.get("stage", "normal"), resume_at=limit if nxt is not None else None):
                    took = True
                    break
                tp += PAUSE_POLL_S
                continue
            if d["action"] in ("take_turn", "interject"):
                await respond(t_dec, d, interject=d["action"] == "interject")
                took = True
                break
            if d["action"] == "backchannel":
                await say(BACKCHANNEL_TOKENS[len(segs) % len(BACKCHANNEL_TOKENS)], t_dec, "backchannel")
            tp += PAUSE_POLL_S
        if nxt is None and partial and not took:
            events.append(dict(t=we + FALLBACK_S, ev="fallback"))
            await respond(we + FALLBACK_S, dict(action="take_turn", tier="t2"))
        i += 1
    return dict(segments=segs, events=events, shifted_words=shifted, shift=shift)
