"""Response tiers. Tier 0 = canned text, Tier 1/2 = OpenAI-compatible vLLM endpoints (streaming, cancellable).

Endpoints come from env CONVAI_T1_URL / CONVAI_T2_URL (http://host:port/v1) and model names CONVAI_T1_MODEL /
CONVAI_T2_MODEL, or from files slurm/endpoint_t1.txt / endpoint_t2.txt written by the serving jobs.
"""
import asyncio, os, re, time
from openai import AsyncOpenAI

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYSTEM_PROMPT = ("You are a helpful assistant in a live spoken-style conversation. Answer directly and concisely; "
                 "use at most a few sentences unless the task needs code or a list.")
CLARIFY_PROMPT = ("The user's latest request is ambiguous. Ask ONE short clarifying question that resolves the "
                  "ambiguity. Do not answer the request yet.")

CANNED = [
    (r"\b(thanks|thank you|thx|appreciate)\b", "You're welcome!"),
    (r"\b(bye|goodbye|see you|that's all|that is all|good night)\b", "Bye! Talk soon."),
    (r"\b(hi|hello|hey|good (morning|afternoon|evening))\b", "Hi! What can I do for you?"),
    (r"\b(ok|okay|got it|perfect|great|cool|sounds good|nice)\b", "Great."),
]
BACKCHANNEL = "mhm"
MAX_HISTORY = 8  # turns (4 exchanges) of history sent to the LLM


def canned(text):
    t = text.lower()
    for pat, reply in CANNED:
        if re.search(pat, t):
            return reply
    return "Sure."


def _endpoint(tier):
    url = os.environ.get(f"CONVAI_{tier.upper()}_URL")
    if not url:
        p = os.path.join(ROOT, "slurm", f"endpoint_{tier}.txt")
        url = open(p).read().strip() if os.path.exists(p) else None
    model = os.environ.get(f"CONVAI_{tier.upper()}_MODEL", {"t1": "qwen3-1.7b", "t2": "qwen3.8-27b"}[tier])
    return url, model


class LLMTier:
    def __init__(self, tier, max_tokens=512):
        self.tier = tier
        url, self.model = _endpoint(tier)
        self.client = AsyncOpenAI(base_url=url, api_key="EMPTY", timeout=600) if url else None
        self.max_tokens = max_tokens

    def _messages(self, history, user_text, clarify=False, extra_system=None):
        sysp = SYSTEM_PROMPT + (" " + CLARIFY_PROMPT if clarify else "") + (" " + extra_system if extra_system else "")
        msgs = [{"role": "system", "content": sysp}]
        for spk, txt in history[-MAX_HISTORY:]:  # bounded: long MIB clips with many replies overflowed t1's 8k context
            msgs.append({"role": "user" if spk == "user" else "assistant", "content": txt})
        msgs.append({"role": "user", "content": user_text})
        return msgs

    async def warm(self, history, partial):
        """FEED: prefill the partial utterance so the final request hits vLLM's prefix cache. Returns wall seconds."""
        t = time.perf_counter()
        await self.client.chat.completions.create(
            model=self.model, messages=self._messages(history, partial), max_tokens=1, temperature=0.0,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}})
        return time.perf_counter() - t

    async def stream(self, history, user_text, clarify=False, extra_system=None, max_tokens=None, temperature=None):
        """Async generator of text deltas. Cancel the consuming task to stop generation (barge-in)."""
        resp = await self.client.chat.completions.create(
            model=self.model, messages=self._messages(history, user_text, clarify, extra_system), max_tokens=max_tokens or self.max_tokens,
            temperature=0.7 if temperature is None else temperature, top_p=0.8, stream=True, stream_options={"include_usage": True},
            extra_body={"chat_template_kwargs": {"enable_thinking": False}})
        try:
            async for chunk in resp:
                if chunk.usage is not None:
                    self.last_usage = chunk.usage
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        finally:
            await resp.close()


class FakeTier:
    """Offline stand-in for tests: fixed latency, deterministic text."""
    def __init__(self, tier, ttft=0.05, per_tok=0.01):
        self.tier, self.ttft, self.per_tok = tier, ttft, per_tok

    async def warm(self, history, partial):
        await asyncio.sleep(self.ttft / 2)
        return self.ttft / 2

    async def stream(self, history, user_text, clarify=False, extra_system=None, max_tokens=None, temperature=None):
        await asyncio.sleep(self.ttft)
        text = "Which one do you mean?" if clarify else f"[{self.tier}] answer to: {user_text}"
        if extra_system and "INTERRUPT:" in extra_system:  # point check: rebut only when the user says something "wrong"
            text = "INTERRUPT: No, that is wrong." if "wrong" in user_text.lower() else "PASS"
        elif extra_system and "REPLY:" in extra_system:  # turn check: reply after a question
            text = f"REPLY: [{self.tier}] answer" if user_text.rstrip().endswith("?") else "WAIT"
        for w in text.split():
            yield w + " "
            await asyncio.sleep(self.per_tok)
