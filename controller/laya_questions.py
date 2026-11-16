"""Laya question schemas for the full-duplex controller (see PLAN.md, Revision 2).

One Laya call per word chunk. Which question set is asked depends on who holds the floor:
  user floor   -> ACTION_USER + TIER
  system floor -> ACTION_SYSTEM (user started talking while the system speaks)
"""

ACTION_USER = {
    "type": "choice",
    "instructions": "The user is still typing or speaking. What should the assistant do right now?",
    "criteria": {
        "wait": "the user is mid-thought; keep listening silently",
        "feed": "enough of the request is clear to start preparing an answer in the background, keep listening",
        "backchannel": "a long clause just ended; give a brief acknowledgment like 'mhm' and keep listening",
        "interject": "a referent or parameter is ambiguous, the ambiguous part is complete, and continuing on a wrong reading costs more than interrupting; ask a clarifying question now",
        "take_turn": "the user's turn is complete; respond now",
    },
}

TIER = {
    "type": "choice",
    "instructions": "Which responder is needed for this request?",
    "criteria": {
        "t0": "greeting, thanks or acknowledgment; a canned reply is enough",
        "t1": "short simple reply or clarifying question; a small model is enough",
        "t2": "complex request needing reasoning or long output; use the large model",
    },
}

ACTION_SYSTEM = {
    "type": "choice",
    "instructions": "The assistant is speaking and the user just said something. What should the assistant do?",
    "criteria": {
        "continue": "the user is only backchanneling or agreeing ('mhm', 'right', 'ok'); keep talking",
        "yield": "the user is correcting, interrupting, changing the request or asking to stop; stop talking and listen",
    },
}

USER_FLOOR = {"action": ACTION_USER, "tier": TIER}
SYSTEM_FLOOR = {"action": ACTION_SYSTEM}

# ---- 2026-11-16: questions for the trained Laya controller (rebut_laya), distilled from rebut_v10's LLM decisions.
# One yes/no question per decision point; the LLM only writes the words once Laya says yes.
Q_REBUT = {"type": "noul",
           "instructions": "The user is still speaking and just finished a sentence. Should the assistant cut in "
                           "right now to correct a mistake or push back on what the user just said?",
           "criteria": {"true": "the latest words contain a factual or reasoning mistake, or a one-sided claim the "
                                "assistant can specifically counter",
                        "false": "correct or roughly correct, a personal preference, a story, a request or chit-chat; "
                                 "keep listening"}}
Q_DONE = {"type": "noul",
          "instructions": "The user has paused. Have they finished their turn, so the assistant should reply now?",
          "criteria": {"true": "the turn is complete and hands the floor to the assistant",
                       "false": "the user is mid-thought or likely to go on after the pause"}}
# barge-in: system/controllers.Q_ADDRESSED (true = stop talking)


def state_text(history, partial, floor="user", system_partial=None, pause=None):
    """Serialize dialogue history + the in-progress utterance into Laya's state string.

    history: list of (speaker, text). Truncated from the left by the caller to fit 512 tokens.
    pause: None, "short" or "long" (Q_DONE states: the user has been silent ~0.8 s / ~1.4 s).
    """
    lines = [f"{spk}: {txt}" for spk, txt in history]
    if floor == "system" and system_partial is not None:
        lines.append(f"assistant (speaking, so far): {system_partial}")
        lines.append(f"user (just said): {partial}")
    elif pause:
        lines.append(f"user (in progress, {pause} pause): {partial}")
    else:
        lines.append(f"user (in progress): {partial}")
    return "\n".join(lines)


# ---- 2026-11-16: the same yes/no questions for a fine-tuned small LLM (Qwen3-1.7B + LoRA, "rebut_qwen").
# One chat turn: the question as the system message, Laya's state text as the user message; the model answers
# "Yes" or "No" and p(yes) is read from the first answer token (training and serving use this same function).
def qwen_messages(state, q):
    sysm = ("You make one timing decision for a voice assistant in a live spoken conversation. "
            f"{q['instructions']} Answer Yes if: {q['criteria']['true']}. Answer No if: {q['criteria']['false']}. "
            "Answer with exactly one word, Yes or No.")
    return [{"role": "system", "content": sysm}, {"role": "user", "content": state}]
