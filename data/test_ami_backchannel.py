"""Unit test for the AMI backchannel labeler on a hand-made two-speaker meeting
(run: .venv/bin/python -m pytest -q data/test_ami_backchannel.py, or plain python)."""
import os, sys, tempfile
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ami_backchannel as A

NS = 'xmlns:nite="http://nite.sourceforge.net/"'
ONTOLOGY = f"""<?xml version="1.0" encoding="ISO-8859-1" standalone="yes"?>
<da-type nite:id="cmrda" name="da-type" {NS}>
   <da-type nite:id="ami_daclass_0" name="minor"><da-type nite:id="ami_da_1" name="bck" gloss="Backchannel"/></da-type>
   <da-type nite:id="ami_daclass_1" name="task"><da-type nite:id="ami_da_4" name="inf" gloss="Inform"/></da-type>
</da-type>"""


def words(spk, toks):
    lines = []
    for i, (tag, st, et, text, extra) in enumerate(toks):
        a = f'nite:id="TST01a.{spk}.words{i}" starttime="{st}" endtime="{et}"{extra}'
        lines.append(f"<{tag} {a}>{text}</{tag}>" if tag == "w" else f"<{tag} {a}/>")
    return f'<nite:root nite:id="TST01a.{spk}.words" {NS}>\n' + "\n".join(lines) + "\n</nite:root>"


def das(spk, acts):
    body = "".join(
        f'<dact nite:id="TST01a.{spk}.da.{k}"><nite:pointer role="da-aspect" href="da-types.xml#id({t})"/>'
        f'<nite:child href="TST01a.{spk}.words.xml#id(TST01a.{spk}.words{a})..id(TST01a.{spk}.words{b})"/></dact>'
        for k, (t, a, b) in enumerate(acts))
    return f'<nite:root nite:id="TST01a.{spk}.dialog-act" {NS}>{body}</nite:root>'


# Speaker A holds the floor: "i think so." (ends 0.8) ... 1.8 s pause ... "and then" (ends 3.0).
# Speaker B: standalone "mhm" at 1.5 (bck) -> only A's "so." ends in [0.5, 1.5] ("think" ends at 0.45);
# then "yeah that works" at 3.1, where "yeah" is a bck act INSIDE a longer turn -> must not label A's "and"/"then".
A_TOKS = [("w", 0.0, 0.2, "I", ""), ("w", 0.2, 0.45, "think", ""), ("vocalsound", 0.45, 0.5, "", ' type="laugh"'),
          ("w", 0.5, 0.8, "so", ""), ("w", 0.8, 0.8, ".", ' punc="true"'),
          ("w", 2.6, 2.8, "and", ""), ("disfmarker", 2.8, 2.8, "", ""), ("w", 2.8, 3.0, "then", "")]
B_TOKS = [("w", 1.5, 1.7, "Mhm", ""), ("w", 1.7, 1.7, ".", ' punc="true"'),
          ("w", 3.1, 3.2, "Yeah", ""), ("w", 3.2, 3.4, "that", ""), ("w", 3.4, 3.6, "works", "")]
A_DAS = [("ami_da_4", 0, 4), ("ami_da_4", 5, 7)]
B_DAS = [("ami_da_1", 0, 1), ("ami_da_1", 2, 2), ("ami_da_4", 3, 4)]


def build():
    d = tempfile.mkdtemp()
    for sub in ("words", "dialogueActs", "ontologies"):
        os.makedirs(os.path.join(d, sub))
    open(os.path.join(d, "ontologies", "da-types.xml"), "w").write(ONTOLOGY)
    for spk, toks, acts in (("A", A_TOKS, A_DAS), ("B", B_TOKS, B_DAS)):
        open(os.path.join(d, "words", f"TST01a.{spk}.words.xml"), "w").write(words(spk, toks))
        open(os.path.join(d, "dialogueActs", f"TST01a.{spk}.dialog-act.xml"), "w").write(das(spk, acts))
    bck = A.bck_type_ids(os.path.join(d, "ontologies", "da-types.xml"))
    stats = Counter()
    rows = A.meeting_rows("TST01a", os.path.join(d, "words"), os.path.join(d, "dialogueActs"), bck, stats)
    return rows, stats, bck


def lab(rows):
    return [(r["meta"]["speaker"], r["state"].splitlines()[-1].split(": ", 1)[1], r["expected"]["action"]) for r in rows]


def test_bck_ontology_lookup():
    _, _, bck = build()
    assert bck == {"ami_da_1"}


def test_exactly_one_backchannel_word():
    rows, stats, _ = build()
    got = lab(rows)
    assert [g for g in got if g[2] == "backchannel"] == [("A", "i think so.", "backchannel")]
    assert all(set(r["expected"]) == {"action"} for r in rows)
    assert stats["bck_acts"] == 2 and stats["bck_matched"] == 1 and stats["bck_in_longer_turn"] == 1


def test_segmentation_and_floor():
    rows, _, _ = build()
    got = lab(rows)
    # A: two utterances (1.8 s gap); laugh/disfluency dropped; B's bck-only "mhm." gets no rows; B's turn does.
    assert got == [("A", "i", "wait"), ("A", "i think", "wait"), ("A", "i think so.", "backchannel"),
                   ("A", "and", "wait"), ("A", "and then", "wait"),
                   ("B", "yeah", "wait"), ("B", "yeah that", "wait"), ("B", "yeah that works", "wait")]
    # history = floor utterances that ended before this one started ("mhm." is not floor, so not in history)
    b0 = rows[5]["state"].splitlines()
    assert b0[:-1] == ["user: i think so.", "user: and then"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
