"""AMI Meeting Corpus (CC BY 4.0) -> controller rows for BACKCHANNEL timing (user floor, action only).

Source: AMI manual annotations v1.6.2, NXT format
  https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip
  (unzipped to data/external/ami/manual_1.6.2; only words/, dialogueActs/ and ontologies/da-types.xml are read)

Backchannel acts: dialogue acts whose da-aspect pointer is the ontology id whose name is "bck"
(gloss "Backchannel", ami_da_1 in v1.6.2; looked up by name in ontologies/da-types.xml, not hard-coded).

Rules (one meeting at a time; only meetings that have dialogue-act annotation are used):
  1. Tokens. Lexical words = <w> elements that are not punctuation and have start/end times. Punctuation tokens
     (<w punc="true">) are appended to the previous word's text. <vocalsound>, <disfmarker>, <gap>,
     <transformerror> are dropped. Text is lowercased as transcribed (truncated words kept as written).
  2. Utterances. Each speaker's lexical words, in time order, are split into utterances wherever the silence
     between consecutive words of that speaker is > GAP (1.0 s). Speakers are segmented independently, so
     overlapping speech by two people gives two utterances.
  3. Floor utterances. An utterance whose lexical words are ALL inside bck acts is the listener's response, not
     a turn: it gets no rows and is not used as history. Every other utterance is a floor utterance.
  4. Standalone bck acts. A bck act counts only if its speaker's utterance containing it is bck-only (rule 3);
     a bck act inside a longer turn by the same speaker ("yeah, so I think ...") is excluded and counted.
  5. Labels. One row per lexical word of every floor utterance. A word of speaker S ending at time e is
     "backchannel" if it is THE word a standalone bck act of another speaker T != S responds to: the latest word of
     S ending in [st - WINDOW, st + TOL] (WINDOW = 1.0 s, TOL = 0.3 s, st = bck start), else "wait". One positive
     per matched bck act (changed 2026-11-14 from "every word ending in [st-1, st]", which marked ~3 words early
     and often missed the word being answered). Never feed/interject/take_turn; no tier.
  6. State. partial = the floor utterance's words so far (left-truncated to the last MAX_PARTIAL words with a
     leading "... "); history = the 2 most recent floor utterances of any speaker that ENDED before this utterance
     started (no future text leaks in), as ("user", text), each left-truncated to MAX_HIST words.
  7. Splits by meeting: the official AMI full-corpus partition (groups.inf.ed.ac.uk/ami/corpus/datasets.shtml),
     SA = train, SB = dev, SC = test. Annotated meetings outside the partition are skipped and counted.
  8. Train cap: if train has more than TRAIN_CAP (60k) rows, "wait" rows are randomly downsampled (seed 0) to
     WAIT_RATIO (5) per backchannel row; all backchannel rows are kept. Dev/test keep every row (complete streams).

Row: {"state": state_text(history, partial), "questions": USER_FLOOR, "expected": {"action": a},
      "meta": {"role": "ami", "kind": "ami", "item_id": "ami-<meeting>.<spk>.<utt>", "word": i, "n_words": n,
               "meeting": m, "speaker": spk, "t_end": e}}

Usage: python data/ami_backchannel.py [--ami data/external/ami/manual_1.6.2] [--out data/ami]
"""
import argparse, bisect, json, os, random, re, sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from controller.laya_questions import USER_FLOOR, state_text  # noqa: E402

GAP = 1.0
WINDOW = 1.0
TOL = 0.3  # a backchannel may start while the speaker is still finishing a word
MAX_PARTIAL = 48
MAX_HIST = 24
N_HIST = 2
TRAIN_CAP = 60000
WAIT_RATIO = 5

NITE = "{http://nite.sourceforge.net/}"

# Official AMI full-corpus partition. An entry matches every meeting whose id starts with it (ES2002 -> ES2002a..d).
PARTITION = {
    "train": "ES2002 ES2005 ES2006 ES2007 ES2008 ES2009 ES2010 ES2012 ES2013 ES2015 ES2016 "
             "IS1000 IS1001 IS1002 IS1003 IS1004 IS1005 IS1006 IS1007 "
             "TS3005 TS3008 TS3009 TS3010 TS3011 TS3012 "
             "EN2001 EN2003 EN2004a EN2005a EN2006 EN2009 "
             "IN1001 IN1002 IN1005 IN1007 IN1008 IN1009 IN1012 IN1013 IN1014 IN1016".split(),
    "dev": "ES2003 ES2011 IS1008 TS3004 TS3006 IB4001 IB4002 IB4003 IB4004 IB4010 IB4011".split(),
    "test": "ES2004 ES2014 IS1009 TS3003 TS3007 EN2002".split(),
}


def split_of(meeting):
    for sp, prefixes in PARTITION.items():
        if any(meeting.startswith(p) for p in prefixes):
            return sp
    return None


def bck_type_ids(da_types_path):
    """Ontology ids whose name is 'bck'."""
    ids = [e.get(NITE + "id") for e in ET.parse(da_types_path).iter("da-type") if e.get("name") == "bck"]
    if not ids:
        raise SystemExit(f"no da-type named 'bck' in {da_types_path}")
    return set(ids)


def load_words(path):
    """-> list of tokens in file order: dict(id, kind in {w, punc, other}, text, st, et)."""
    out = []
    for e in ET.parse(path).getroot():
        tag = e.tag.replace(NITE, "nite:")
        st, et = e.get("starttime"), e.get("endtime")
        tok = {"id": e.get(NITE + "id"), "text": (e.text or "").strip(),
               "st": float(st) if st not in (None, "") else None, "et": float(et) if et not in (None, "") else None}
        if tag == "w":
            tok["kind"] = "punc" if e.get("punc") == "true" else "w"
        else:
            tok["kind"] = "other"
        out.append(tok)
    return out


HREF = re.compile(r"^([^#]+)#id\(([^)]+)\)(?:\.\.id\(([^)]+)\))?$")


def load_das(path, bck_ids):
    """-> list of (is_bck, [(words_file, first_id, last_id), ...])."""
    out = []
    for d in ET.parse(path).getroot().iter("dact"):
        types = [p.get("href", "") for p in d.iter(NITE + "pointer") if p.get("role") == "da-aspect"]
        is_bck = any(t.split("#id(")[-1].rstrip(")") in bck_ids for t in types)
        spans = []
        for c in d.iter(NITE + "child"):
            m = HREF.match(c.get("href", ""))
            if m:
                spans.append((m.group(1), m.group(2), m.group(3) or m.group(2)))
        out.append((is_bck, spans))
    return out


def build_meeting(tokens_by_spk, das_by_spk):
    """tokens_by_spk: {spk: [token]}, das_by_spk: {spk: [(is_bck, spans)]}.
    Returns (utterances, bck_acts, stats). utterance = dict(spk, words=[dict(text, st, et, da)], floor=bool);
    bck_act = dict(spk, st, utt=index into utterances or None)."""
    stats = Counter()
    pos = {}  # token id -> (spk, index)
    for spk, toks in tokens_by_spk.items():
        for i, t in enumerate(toks):
            pos[t["id"]] = (spk, i)
    da_label = {}  # (spk, token index) -> "bck" | "other"
    acts = []  # (spk, [(spk, idx)...]) for bck acts
    for spk, das in das_by_spk.items():
        for is_bck, spans in das:
            covered = []
            for _, a, b in spans:
                if a not in pos or b not in pos or pos[a][0] != pos[b][0]:
                    stats["da_bad_span"] += 1
                    continue
                s, i0 = pos[a]
                covered += [(s, i) for i in range(i0, pos[b][1] + 1)]
            for k in covered:
                # a word in both a bck and another act is treated as non-bck
                da_label[k] = "bck" if is_bck and da_label.get(k, "bck") == "bck" else "other"
            if is_bck:
                acts.append((spk, covered))
    utts = []
    where = {}  # (spk, token index) -> utterance index
    for spk, toks in sorted(tokens_by_spk.items()):
        cur, last_et = None, None
        lex = [i for i, t in enumerate(toks) if t["kind"] == "w" and t["st"] is not None and t["et"] is not None]
        stats["words_untimed"] += sum(1 for t in toks if t["kind"] == "w" and (t["st"] is None or t["et"] is None))
        lex_set = set(lex)
        prev_lex = None
        for i, t in enumerate(toks):
            if t["kind"] == "punc" and prev_lex is not None and cur is not None and t["text"]:
                cur["words"][-1]["text"] += t["text"]
                continue
            if i not in lex_set:
                continue
            if cur is None or t["st"] - last_et > GAP:
                cur = {"spk": spk, "words": []}
                utts.append(cur)
            cur["words"].append({"text": t["text"].lower(), "st": t["st"], "et": t["et"],
                                 "da": da_label.get((spk, i))})
            where[(spk, i)] = len(utts) - 1
            last_et = max(last_et or t["et"], t["et"])
            prev_lex = i
    for u in utts:
        u["floor"] = not all(w["da"] == "bck" for w in u["words"])
        u["st"], u["et"] = u["words"][0]["st"], max(w["et"] for w in u["words"])
    bck = []
    for spk, covered in acts:
        lexc = [k for k in covered if k in where]
        if not lexc:
            stats["bck_no_timed_word"] += 1
            continue
        ui = where[lexc[0]]
        st = min(tokens_by_spk[k[0]][k[1]]["st"] for k in lexc)
        bck.append({"spk": spk, "st": st, "standalone": not utts[ui]["floor"]})
    return utts, bck, stats


def label_meeting(meeting, utts, bck, stats):
    """Rows for one meeting (in utterance-start order, words in order)."""
    floor = sorted([u for u in utts if u["floor"]], key=lambda u: (u["st"], u["spk"]))
    # word-level label: index all floor words by end time
    ends = []  # (et, utt_pos, word_idx)
    for ui, u in enumerate(floor):
        for wi, w in enumerate(u["words"]):
            ends.append((w["et"], ui, wi))
    ends.sort()
    et_list = [e[0] for e in ends]
    pos_words = set()
    words_per_match = []
    for b in bck:
        stats["bck_acts"] += 1
        if not b["standalone"]:
            stats["bck_in_longer_turn"] += 1
            continue
        lo, hi = bisect.bisect_left(et_list, b["st"] - WINDOW), bisect.bisect_right(et_list, b["st"] + TOL)
        cand = [(et, ui, wi) for et, ui, wi in ends[lo:hi] if floor[ui]["spk"] != b["spk"]]
        hits = [max(cand)[1:]] if cand else []  # ONE positive: the last word the speaker finished as the listener spoke
        if hits:
            stats["bck_matched"] += 1
            words_per_match.append(len(hits))
            pos_words.update(hits)
        else:
            stats["bck_unmatched"] += 1
    stats["words_per_matched_bck_sum"] += sum(words_per_match)
    by_end = sorted(range(len(floor)), key=lambda i: floor[i]["et"])
    end_times = [floor[i]["et"] for i in by_end]
    rows = []
    for ui, u in enumerate(floor):
        k = bisect.bisect_left(end_times, u["st"])  # utterances that ended strictly before this one started
        prev = [floor[i] for i in by_end[:k]][-N_HIST:]
        hist = [("user", trunc([w["text"] for w in p["words"]], MAX_HIST)) for p in prev]
        texts = [w["text"] for w in u["words"]]
        item_id = f"ami-{meeting}.{u['spk']}.{ui:04d}"
        for wi, w in enumerate(u["words"]):
            action = "backchannel" if (ui, wi) in pos_words else "wait"
            rows.append({"state": state_text(hist, trunc(texts[:wi + 1], MAX_PARTIAL)), "questions": USER_FLOOR,
                         "expected": {"action": action},
                         "meta": {"role": "ami", "kind": "ami", "item_id": item_id, "word": wi,
                                  "n_words": len(u["words"]), "meeting": meeting, "speaker": u["spk"],
                                  "t_end": w["et"]}})
    return rows


def trunc(words, n):
    return " ".join(words) if len(words) <= n else "... " + " ".join(words[-n:])


def meeting_rows(meeting, words_dir, da_dir, bck_ids, stats):
    tokens, das = {}, {}
    for f in sorted(os.listdir(words_dir)):
        if f.startswith(meeting + ".") and f.endswith(".words.xml"):
            tokens[f.split(".")[1]] = load_words(os.path.join(words_dir, f))
    for f in sorted(os.listdir(da_dir)):
        if f.startswith(meeting + ".") and f.endswith(".dialog-act.xml"):
            das[f.split(".")[1]] = load_das(os.path.join(da_dir, f), bck_ids)
    utts, bck, st = build_meeting(tokens, das)
    stats.update(st)
    return label_meeting(meeting, utts, bck, stats)


def main():
    root = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--ami", default=os.path.join(root, "external", "ami", "manual_1.6.2"))
    ap.add_argument("--out", default=os.path.join(root, "ami"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    words_dir, da_dir = os.path.join(a.ami, "words"), os.path.join(a.ami, "dialogueActs")
    bck_ids = bck_type_ids(os.path.join(a.ami, "ontologies", "da-types.xml"))
    meetings = sorted({f.split(".")[0] for f in os.listdir(da_dir) if f.endswith(".dialog-act.xml")})
    stats = {sp: Counter() for sp in PARTITION}
    split_rows = defaultdict(list)
    split_meetings = defaultdict(list)
    skipped = []
    for m in meetings:
        sp = split_of(m)
        if sp is None:
            skipped.append(m)
            continue
        split_rows[sp] += meeting_rows(m, words_dir, da_dir, bck_ids, stats[sp])
        split_meetings[sp].append(m)
    os.makedirs(a.out, exist_ok=True)
    out_stats = {"source": "https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip",
                 "bck_ontology_ids": sorted(bck_ids), "gap_s": GAP, "window_s": WINDOW,
                 "partition": "AMI full-corpus (SA/SB/SC)", "meetings_skipped_not_in_partition": skipped}
    rng = random.Random(a.seed)
    for sp in ("train", "dev", "test"):
        rows = split_rows[sp]
        s = stats[sp]
        c = Counter(r["expected"]["action"] for r in rows)
        info = {"meetings": len(split_meetings[sp]), "rows_all": len(rows), "backchannel_all": c["backchannel"],
                "backchannel_rate_all": round(c["backchannel"] / max(1, len(rows)), 4)}
        if sp == "train" and len(rows) > TRAIN_CAP:
            pos = [r for r in rows if r["expected"]["action"] == "backchannel"]
            neg = [r for r in rows if r["expected"]["action"] == "wait"]
            keep = set(rng.sample(range(len(neg)), min(len(neg), WAIT_RATIO * len(pos))))
            rows = [r for r in rows if r["expected"]["action"] == "backchannel"] + [neg[i] for i in sorted(keep)]
            rng.shuffle(rows)
            info["downsampled_wait_to_ratio"] = f"1:{WAIT_RATIO}"
        c = Counter(r["expected"]["action"] for r in rows)
        info.update(rows=len(rows), backchannel=c["backchannel"], wait=c["wait"],
                    backchannel_rate=round(c["backchannel"] / max(1, len(rows)), 4))
        n_m = s["bck_matched"]
        info.update(bck_acts=s["bck_acts"], bck_in_longer_turn=s["bck_in_longer_turn"],
                    bck_standalone=s["bck_acts"] - s["bck_in_longer_turn"], bck_matched=n_m,
                    bck_unmatched=s["bck_unmatched"],
                    words_per_matched_bck=round(s["words_per_matched_bck_sum"] / max(1, n_m), 2),
                    words_untimed=s["words_untimed"], da_bad_span=s["da_bad_span"],
                    bck_no_timed_word=s["bck_no_timed_word"])
        out_stats[sp] = info
        with open(os.path.join(a.out, f"{sp}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(sp, json.dumps(info))
    json.dump(out_stats, open(os.path.join(a.out, "_stats.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
