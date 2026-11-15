"""Run MIB's own CLI with one judge-format adapter. Usage: same args as `python -m mib_eval ...`.

MIB's parser reads the verdict as a parenthesised label ("Final verdict: (1)"). Our open judge (Mistral-Small-3.2)
often writes the word instead ("Final verdict: Valid"). When no label is found, this maps the word on the last
"Final verdict" line to the label MIB's own prompt assigns it (validity: 1 valid / 2 invalid / 3 unrelated;
last-response validity: A / B / C). Everything else is MIB's unmodified code.
"""
import os, re, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party", "mib"))
from mib_eval import taxonomy, cli  # noqa: E402

WORDS = {"123": {"valid": "1", "invalid": "2", "unrelated": "3"}, "ABC": {"valid": "A", "invalid": "B", "unrelated": "C"}}
_orig = taxonomy._verdict


def _verdict(judgement, choices):
    got = _orig(judgement, choices)
    if got is not None or not judgement or choices not in WORDS:
        return got
    for line in reversed(re.findall(r"Final verdict[^\n]*", judgement, re.I)):
        w = re.findall(r"\b(valid|invalid|unrelated)\b", line, re.I)
        if w:
            return WORDS[choices][w[-1].lower()]
    return None


taxonomy._verdict = _verdict

if __name__ == "__main__":
    sys.exit(cli.main(sys.argv[1:]))
