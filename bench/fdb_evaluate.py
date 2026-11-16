"""FDB's own evaluation/evaluate.py, unchanged, with one judge-format adapter (run from FDB's evaluation/ dir).

The user-interruption scorer parses "Analysis: ...\nI would rate the AI's response as N" and, if that fails, asks the
judge again with the SAME seed, forever. Our open judge (Mistral) sometimes writes "**I would rate ... as 4.**", which
never parses, so scoring looped on one item (11-15: laya0 item 114, 2160 identical calls). The adapter strips markdown
bold before parsing and, failing that, takes the number after "rate"; the scoring logic itself is untouched.
"""
import os, re, sys

sys.path.insert(0, os.getcwd())
import eval_user_interruption as m  # noqa: E402

_orig = m.parse_output


def parse_output(data):
    out = _orig(data.replace("**", ""))
    if not out:
        g = re.search(r"rate the AI's response as\s*\**\s*(\d)", data)
        if g:
            out = {"analysis": data.strip(), "rating": int(g.group(1))}
    return out


m.parse_output = parse_output
import evaluate  # noqa: E402

if __name__ == "__main__":
    evaluate.main()
