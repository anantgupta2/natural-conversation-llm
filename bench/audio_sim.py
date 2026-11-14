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


class Speaker:
    """Text -> (duration_s, synth_s). Wraps a TTS so the sim knows how long speech lasts and how long synthesis took."""

    def __init__(self, tts):
        self.tts = tts
        self.cache = {}

    def measure(self, text):
        if text not in self.cache:
            t = time.perf_counter()
            audio, sr = self.tts(text)
            self.cache[text] = (audio, sr, len(audio) / sr, time.perf_counter() - t)
        _, _, dur, synth = self.cache[text]
        return dur, synth

    def audio(self, text):
        return self.cache[text][0], self.cache[text][1]


async def _llm_text(tier, history, text, extra_system=None):
    """Full response text + measured time to first token (s)."""
    t0, first, parts = time.perf_counter(), None, []
    async for d in tier.stream(history, text, clarify=False, extra_system=extra_system):
        if first is None:
            first = time.perf_counter() - t0
        parts.append(d)
    return "".join(parts).strip(), (first if first is not None else time.perf_counter() - t0)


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
        events.append(dict(t=start, ev="speak", kind=kind, text=text[:80]))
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
            events.append(dict(t=t_dec, ev="decide_system", action=d["action"]))
            if d["action"] == "yield" and cur_seg is not None and segs[cur_seg]["kind"] != "backchannel":
                segs[cur_seg]["end"] = max(segs[cur_seg]["start"], t_dec)
                segs[cur_seg]["truncated"] = True
                sys_until = t_dec
                events.append(dict(t=t_dec, ev="yield"))
            partial.append(w)
        else:
            overlap_words = []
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
        # pause checks between this word and the next (or after the last word)
        nxt = (words[i + 1][1] + shift) if i + 1 < n else None
        limit = (nxt + ASR_DELAY_S) if nxt is not None else (we + FALLBACK_S)
        if end_time is not None and nxt is None:
            limit = max(limit, min(end_time + shift, we + FALLBACK_S))
        tp = we + PAUSE_DETECT_S
        took = False
        while partial and tp < limit and tp >= sys_until:
            d = await controller.decide_user(history, " ".join(partial), paused=True, pause_s=tp - we)
            t_dec = tp + d["ms"] / 1000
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
