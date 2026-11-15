"""Run MIB's own ASR CLI (same args as `python -m mib_eval.asr`), with one change for very long audio.

Parakeet's full attention runs out of GPU memory on recordings of tens of minutes (zero-shot Laya answers at nearly
every pause, and MIB's halt protocol stretches a 76 s clip to 23-64 min, mostly inserted silence). Local attention
fits but garbles these files (it dropped the spoken question). So files longer than LONG_S are cut at silent
stretches (>= MIN_GAP_S below SIL_RMS), each piece is transcribed by the SAME unchanged model, and word timestamps
are shifted back by the piece's start. Shorter files go through MIB's code untouched.
"""
import os, sys, tempfile

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party", "mib"))
from mib_eval import asr  # noqa: E402

LONG_S, MIN_GAP_S, SIL_RMS, FRAME_S, MAX_PIECE_S = 600.0, 1.0, 1e-3, 0.05, 300.0
_orig = asr.transcribe_audio_file


def pieces(y, sr):
    """[(start_sample, end_sample)] of speech regions, split in the middle of silent runs >= MIN_GAP_S."""
    f = int(FRAME_S * sr)
    n = len(y) // f
    rms = np.sqrt((y[: n * f].reshape(n, f) ** 2).mean(axis=1))
    silent = rms < SIL_RMS
    cuts = [0]  # cut in the middle of each silent run that is long enough
    i = 0
    while i < n:
        if silent[i]:
            j = i
            while j < n and silent[j]:
                j += 1
            if (j - i) * FRAME_S >= MIN_GAP_S and i > 0 and j < n:
                cuts.append(((i + j) // 2) * f)
            i = j
        else:
            i += 1
    cuts.append(len(y))
    out = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        while b - a > MAX_PIECE_S * sr:  # no silence to cut at: hard split
            out.append((a, a + int(MAX_PIECE_S * sr))); a += int(MAX_PIECE_S * sr)
        seg = y[a:b]
        if len(seg) and np.sqrt((seg ** 2).mean()) >= SIL_RMS / 4:
            out.append((a, b))
    return out


def transcribe_audio_file(audio_path, asr_model):
    if sf.info(str(audio_path)).duration <= LONG_S:
        return _orig(audio_path, asr_model)
    y, sr = sf.read(str(audio_path))
    if y.ndim > 1:
        y = y.mean(axis=1)
    words, chunks = [], []
    for a, b in pieces(y, sr):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            sf.write(tmp.name, y[a:b], sr)
        try:
            r = _orig(tmp.name, asr_model)
        finally:
            os.unlink(tmp.name)
        off = a / sr
        for c in r["chunks"]:
            chunks.append({"text": c["text"], "timestamp": [c["timestamp"][0] + off, c["timestamp"][1] + off]})
            words.append(c["text"])
    return {"text": " ".join(words), "chunks": chunks}


asr.transcribe_audio_file = transcribe_audio_file

if __name__ == "__main__":
    sys.exit(asr.main(sys.argv[1:]))
