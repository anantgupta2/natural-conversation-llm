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


def state_text(history, partial, floor="user", system_partial=None):
    """Serialize dialogue history + the in-progress utterance into Laya's state string.

    history: list of (speaker, text). Truncated from the left by the caller to fit 512 tokens.
    """
    lines = [f"{spk}: {txt}" for spk, txt in history]
    if floor == "system" and system_partial is not None:
        lines.append(f"assistant (speaking, so far): {system_partial}")
        lines.append(f"user (just said): {partial}")
    else:
        lines.append(f"user (in progress): {partial}")
    return "\n".join(lines)
