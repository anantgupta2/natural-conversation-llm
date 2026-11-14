"""Unit tests for the label rules (run: .venv/bin/python -m pytest -q data/test_label_prefixes.py, or plain python)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import label_prefixes as L

AMB = dict(kind="ambiguous", history=[], request="book me a flight to Portland on Friday morning",
           ambiguity_span="Portland", control="book me a flight to Portland, Maine on Friday morning", tier="t2")
AMB_PREFIX = dict(kind="ambiguous", history=[{"speaker": "user", "text": "I have two reports, Q2 and Q3."}],
                  request="summarize the report", ambiguity_span="the report",
                  control="summarize the report for Q3 please", tier="t2")


def acts(rows, role=None):
    return [(r["state"].split(": ", 1)[-1], r["expected"]["action"]) for r in rows if role is None or r["meta"]["role"] == role]


def test_interject_after_divergence():
    rows, meta = L.rows_for_item(AMB)
    a = acts(rows, "ambiguous")
    # words: book me a flight to Portland on ... ; span ends at index 5; control diverges at index 6 ("on" vs "Maine")
    assert meta["earliest_interject"] == 6
    assert all(x[1] != "interject" for x in a[:6])
    assert a[6][1] == "interject" and a[-1] == (AMB["request"] + L.PAUSE, "interject")


def test_control_never_interjects_and_ends_with_take_turn():
    rows, _ = L.rows_for_item(AMB)
    c = acts(rows, "control")
    assert all(x[1] != "interject" for x in c)
    assert c[-1][1] == "take_turn" and c[-1][0].endswith(L.PAUSE)
    assert sum(x[1] == "take_turn" for x in c) == 1


def test_shared_prefixes_agree():
    rows, _ = L.rows_for_item(AMB)
    lab = {}
    for r in rows:
        lab.setdefault(r["state"], set()).add(r["expected"]["action"])
    assert all(len(v) == 1 for v in lab.values()), {k: v for k, v in lab.items() if len(v) > 1}


def test_ambiguous_prefix_of_control_interjects_only_at_pause():
    rows, meta = L.rows_for_item(AMB_PREFIX)
    a = acts(rows, "ambiguous")
    assert meta["earliest_interject"] == 3
    assert [x[1] for x in a[:-1]] == ["wait"] * 3 and a[-1][1] == "interject"


def test_feed_once_on_t2_at_boundary():
    rows = L.user_rows([], "write a function that parses CSV files, and then plot the column totals for me".split(), "t2")
    acts_ = [r["expected"]["action"] for r in rows]
    assert acts_.count("feed") == 1 and acts_[-1] == "take_turn"


def test_endturn_mid_pause_waits():
    it = dict(kind="endturn", request="I need a flight to um Denver on Friday", pause_after="I need a flight to um", tier="t2")
    rows, _ = L.rows_for_item(it)
    pauses = [r for r in rows if r["state"].endswith(L.PAUSE)]
    assert [r["expected"]["action"] for r in pauses] == ["wait", "take_turn"]


def test_bargein_rows():
    it = dict(kind="bargein", request="find flights", reply="Sure, the first flight leaves at nine", cut_at="Sure, the first",
              interruptions=[{"text": "mhm", "label": "continue"}, {"text": "no wait, Maine", "label": "yield"}])
    rows, _ = L.rows_for_item(it)
    assert [r["expected"]["action"] for r in rows] == ["continue", "yield", "yield", "yield"]
    assert set(rows[0]["questions"]) == {"action"}


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
