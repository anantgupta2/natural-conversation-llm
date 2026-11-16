"""AMI Meeting Corpus (CC BY 4.0) -> human Q_DONE rows for the trained Laya controller (rebut_laya).

Same source, tokens, utterances and floor/backchannel split as data/ami_backchannel.py (rules 1-4 there).
A decision point is the last word w of speaker S before a silence: no floor speech by anyone between w's end e and
the next floor word. With g = (start of that next floor word) - e:
  g >= SHORT (0.8 s) -> a "short" pause row;  g >= LONG (1.4 s) -> also a "long" pause row  (the runtime asks at
  turn_pause_s 0.8 and long_pause_s 1.4).
  label done = the next floor word is ANOTHER speaker's (the floor changed hands); S speaking next = not done.
Words that another speaker's floor speech overlaps, and silences longer than MAX_GAP (10 s, end of a topic or a
recording gap), give no rows. Backchannels (bck-only utterances) neither end a silence nor take the floor.
State: partial = S's floor words since another speaker last held the floor (last MAX_PARTIAL words); history = the
N_HIST floor stretches before it, S's as "user" and everyone else's as "assistant" (a two-party view: the others
play the listener the assistant will be).
Splits: official AMI partition (train SA, dev SB; test SC unused). Train is capped at TRAIN_CAP rows, dev at
DEV_CAP, by uniform sampling (seed 0), natural label balance kept.
Usage: python data/ami_turnend.py   -> data/ami_turnend/{train,dev}.jsonl + _stats.json
"""
import json, os, random, sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from data.ami_backchannel import (PARTITION, bck_type_ids, build_meeting, load_das, load_words,  # noqa: E402
                                  split_of, trunc)
from controller.laya_questions import Q_DONE, state_text  # noqa: E402

SHORT, LONG, MAX_GAP = 0.8, 1.4, 10.0
MAX_PARTIAL, MAX_HIST, N_HIST = 48, 24, 2
TRAIN_CAP, DEV_CAP = 6000, 1500
AMI = os.path.join(ROOT, "data", "external", "ami", "manual_1.6.2")
OUT = os.path.join(ROOT, "data", "ami_turnend")


def meeting_rows(meeting, words_dir, da_dir, bck_ids, stats):
    tokens, das = {}, {}
    for f in sorted(os.listdir(words_dir)):
        if f.startswith(meeting + ".") and f.endswith(".words.xml"):
            tokens[f.split(".")[1]] = load_words(os.path.join(words_dir, f))
    for f in sorted(os.listdir(da_dir)):
        if f.startswith(meeting + ".") and f.endswith(".dialog-act.xml"):
            das[f.split(".")[1]] = load_das(os.path.join(da_dir, f), bck_ids)
    utts, _, _ = build_meeting(tokens, das)
    words = sorted(((w["st"], w["et"], u["spk"], w["text"]) for u in utts if u["floor"] for w in u["words"]),
                   key=lambda x: (x[0], x[1]))
    rows = []
    stretches = []  # [spk, [words]] consecutive floor words of one speaker
    for i, (st, et, spk, text) in enumerate(words):
        if stretches and stretches[-1][0] == spk:
            stretches[-1][1].append(text)
        else:
            stretches.append([spk, [text]])
        if i + 1 >= len(words):
            break
        # silence after this word: nobody's floor speech until the next floor word, and no overlap still running
        running_end = max(w[1] for w in words[max(0, i - 20):i + 1])
        if running_end > et + 1e-6:
            stats["overlapped"] += 1
            continue
        nxt = words[i + 1]
        g = nxt[0] - et
        if g < SHORT:
            continue
        if g > MAX_GAP:
            stats["gap_too_long"] += 1
            continue
        done = nxt[2] != spk
        partial = trunc(stretches[-1][1], MAX_PARTIAL)
        hist = [("user" if s == spk else "assistant", trunc(ws, MAX_HIST)) for s, ws in stretches[-1 - N_HIST:-1]]
        for stage, need in (("short", SHORT), ("long", LONG)):
            if g >= need:
                rows.append({"state": state_text(hist, partial, pause=stage), "questions": {"done": Q_DONE},
                             "expected": {"done": done},
                             "meta": {"role": "distill", "source": "ami", "item_id": f"ami-{meeting}", "kind": "ami",
                                      "q": "done", "stage": stage, "gap": round(g, 2), "speaker": spk,
                                      "t_end": et}})
                stats[f"{stage}_{done}"] += 1
    return rows


def main():
    words_dir, da_dir = os.path.join(AMI, "words"), os.path.join(AMI, "dialogueActs")
    bck_ids = bck_type_ids(os.path.join(AMI, "ontologies", "da-types.xml"))
    meetings = sorted({f.split(".")[0] for f in os.listdir(da_dir) if f.endswith(".dialog-act.xml")})
    os.makedirs(OUT, exist_ok=True)
    rng, info = random.Random(0), {}
    rows = {"train": [], "dev": []}
    stats = {sp: Counter() for sp in rows}
    for m in meetings:
        sp = split_of(m)
        if sp in rows:
            rows[sp] += meeting_rows(m, words_dir, da_dir, bck_ids, stats[sp])
    for sp, cap in (("train", TRAIN_CAP), ("dev", DEV_CAP)):
        rs = rows[sp]
        n_all = len(rs)
        if len(rs) > cap:
            rs = rng.sample(rs, cap)
        c = Counter((r["meta"]["stage"], r["expected"]["done"]) for r in rs)
        info[sp] = {"rows_all": n_all, "rows": len(rs), **{f"{s}_done={d}": n for (s, d), n in sorted(c.items())},
                    **{k: v for k, v in stats[sp].items()}}
        with open(os.path.join(OUT, f"{sp}.jsonl"), "w") as f:
            for r in rs:
                f.write(json.dumps(r) + "\n")
        print(sp, json.dumps(info[sp]))
    json.dump(info, open(os.path.join(OUT, "_stats.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
