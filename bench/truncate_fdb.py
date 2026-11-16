"""Cut existing FDB outputs to their input's length (the FDB protocol; see run_audio.render). Idempotent.

python bench/truncate_fdb.py rebut_v7 [more tags]
Before 11-15 run_audio rendered past the input end, so every reply after the clip ended was scored (pause-handling
TOR ~1.0 for every system, since those clips end 0.15-0.32 s after the last word).
"""
import glob, os, sys

import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

for tag in sys.argv[1:]:
    n_cut = n_all = 0
    for out in sorted(glob.glob(os.path.join(ROOT, "runs", "bench", "fdb", "*", tag, "*", "*output.wav"))):
        inp = out.replace("output.wav", "input.wav")
        y, sr = sf.read(out)
        n = int(sf.info(inp).duration * sr)
        n_all += 1
        if len(y) > n:
            tmp = out[:-4] + ".tmp.wav"
            sf.write(tmp, y[:n], sr); os.replace(tmp, out); n_cut += 1
    print(f"{tag}: cut {n_cut}/{n_all} FDB outputs to input length")
