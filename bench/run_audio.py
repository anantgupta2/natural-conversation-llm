"""Run our agent on an audio benchmark and write the benchmark's expected layout.

python bench/run_audio.py --bench fdb --task v1.0/candor_pause_handling --controller silence [--limit N]
python bench/run_audio.py --bench mib --task gsm8k_full_duplex --controller laya0

For each sample: Parakeet word timestamps of the user audio (cached), bench/audio_sim.simulate, Kokoro TTS,
output.wav on the input clock. Output root: runs/bench/<bench>/<task>/<controller>/<id>/ holding output.wav,
sim.json (segments + events) and symlinks to every input/metadata file of the sample, so the benchmark's own
ASR and scoring scripts run on that root unchanged. MIB items also get padded_input.wav (halt protocol).
"""
import argparse, asyncio, glob, json, os, sys

import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bench.audio_sim import Speaker, simulate  # noqa: E402
from bench.run_synthetic import make_controller  # noqa: E402
from system.tiers import FakeTier, LLMTier, canned  # noqa: E402

DATA = {"fdb": os.path.join(ROOT, "data", "external", "fdb"), "mib": os.path.join(ROOT, "data", "external", "mib", "mib_gsm8k", "mib_gsm8k")}
OUT_SR = 24000


def sample_dirs(bench, task):
    if bench == "fdb":
        name = task.split("/")[-1]
        base = os.path.join(DATA["fdb"], task, name)
    else:
        base = os.path.join(DATA["mib"], task)
    ds = [d for d in glob.glob(os.path.join(base, "*")) if os.path.isdir(d)]
    return sorted(ds, key=lambda d: int(os.path.basename(d)) if os.path.basename(d).isdigit() else 10 ** 9)


def input_wav(bench, d):
    return os.path.join(d, "input.wav") if bench == "fdb" else os.path.join(d, os.path.basename(d) + ".wav")


class ASR:
    """Parakeet-TDT 0.6B v2 word timestamps (the model both benchmarks use for scoring)."""

    def __init__(self):
        import nemo.collections.asr as nemo_asr
        import torch
        self.m = nemo_asr.models.ASRModel.from_pretrained(model_name="nvidia/parakeet-tdt-0.6b-v2").eval()
        if torch.cuda.is_available():
            self.m = self.m.cuda()

    def words(self, wav_path, cache_path):
        if os.path.exists(cache_path):
            return [tuple(x) for x in json.load(open(cache_path))]
        import tempfile, librosa
        y, sr = sf.read(wav_path)
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != 16000:
            y = librosa.resample(y, orig_sr=sr, target_sr=16000); sr = 16000
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            sf.write(tmp.name, y, sr)
            out = self.m.transcribe([tmp.name], timestamps=True)[0]
        os.unlink(tmp.name)
        ws = [(w["word"], float(w["start"]), float(w["end"])) for w in out.timestamp["word"]]
        json.dump(ws, open(cache_path, "w"))
        return ws


class Kokoro:
    def __init__(self, voice="af_heart"):
        from kokoro import KPipeline
        self.p, self.voice = KPipeline(lang_code="a"), voice

    def __call__(self, text):
        chunks = [a for _, _, a in self.p(text, voice=self.voice)]
        audio = np.concatenate([np.asarray(c, dtype=np.float32) for c in chunks]) if chunks else np.zeros(1, np.float32)
        return audio, OUT_SR


def render(segments, speaker, n_seconds, exact=False):
    """exact: output exactly n_seconds long (FDB protocol: the reference clients for Moshi, Gemini and GPT-Realtime
    record the model for the input's duration only, so speech after the input ends is never heard or scored)."""
    n = int(n_seconds * OUT_SR) if exact else int(max(n_seconds, max([s["end"] for s in segments] or [0])) * OUT_SR) + OUT_SR
    out = np.zeros(n, dtype=np.float32)
    for s in segments:
        audio, _ = speaker.audio(s["text"])
        a = int(s["start"] * OUT_SR)
        keep = audio[: max(0, int((s["end"] - s["start"]) * OUT_SR))]
        out[a:a + len(keep)] += keep[: max(0, n - a)]
    return np.clip(out, -1, 1)


def padded_input(wav_path, shifted_words, words, out_path):
    """MIB: rebuild the user clip with the inserted halt pauses (piecewise shift at word boundaries)."""
    y, sr = sf.read(wav_path)
    if y.ndim > 1:
        y = y.mean(axis=1)
    pieces, last_src, last_shift = [], 0, 0.0
    for (w, s0, e0), (_, s1, _) in zip(words, shifted_words):
        sh = s1 - s0
        if sh > last_shift + 1e-6:
            cut = int(s0 * sr)
            pieces.append(y[last_src:cut]); pieces.append(np.zeros(int((sh - last_shift) * sr)))
            last_src, last_shift = cut, sh
    pieces.append(y[last_src:])
    sf.write(out_path, np.concatenate(pieces), sr)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", choices=["fdb", "mib"], required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--controller", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fake-tiers", action="store_true")
    ap.add_argument("--concurrency", type=int, default=4)
    a = ap.parse_args()
    dirs = sample_dirs(a.bench, a.task)[: a.limit or None]
    tag = a.controller.replace("laya:", "laya_").replace("/", "_")
    out_root = os.path.join(ROOT, "runs", "bench", a.bench, a.task.replace("/", "_"), tag)
    cache_root = os.path.join(ROOT, "runs", "bench", "_asr_cache", a.bench, a.task.replace("/", "_"))
    os.makedirs(out_root, exist_ok=True); os.makedirs(cache_root, exist_ok=True)
    ctl = make_controller(a.controller, "dev")
    tiers = ({"t1": FakeTier("t1"), "t2": FakeTier("t2")} if a.fake_tiers else {"t1": LLMTier("t1"), "t2": LLMTier("t2")})
    asr, speaker = ASR(), Speaker(Kokoro())
    if not a.fake_tiers:  # warm the LLM servers so first-request compile time is not counted (31 s TTFT seen 11-15)
        for _ in range(3):
            await asyncio.gather(*(t.warm([], "Hello, how are you today?") for t in tiers.values()))
    print(f"{len(dirs)} samples -> {out_root}", flush=True)
    sem, gpu_lock = asyncio.Semaphore(a.concurrency), asyncio.Lock()

    async def one(d):
        sid = os.path.basename(d)
        od = os.path.join(out_root, sid)
        # (input clip, output name): FDB v1.5 also scores the reply to a clean, no-overlap copy of the input
        jobs = [(input_wav(a.bench, d), "output.wav")]
        if os.path.exists(os.path.join(d, "clean_input.wav")):
            jobs.append((os.path.join(d, "clean_input.wav"), "clean_output.wav"))
        jobs = [(w, o) for w, o in jobs if not os.path.exists(os.path.join(od, o))]
        if not jobs:
            return
        async with sem:
            os.makedirs(od, exist_ok=True)
            for f in os.listdir(d):  # metadata + inputs, unchanged
                dst = os.path.join(od, f)
                if not os.path.lexists(dst):
                    os.symlink(os.path.join(d, f), dst)
            if a.bench == "mib" and not os.path.lexists(os.path.join(od, "input.wav")):
                os.symlink(input_wav(a.bench, d), os.path.join(od, "input.wav"))  # MIB expects the original clip as input.wav
            for wav, out_name in jobs:
                stem = out_name[:-len(".wav")]
                # inline, not in a thread: Parakeet's CUDA-graph decoding racing Kokoro on the same GPU raised
                # "Offset increment outside graph capture" (2/216 samples, 11-14)
                cache = os.path.join(cache_root, f"{sid}.json" if out_name == "output.wav" else f"{sid}.{stem}.json")
                words = asr.words(wav, cache)
                dur = sf.info(wav).duration
                halt = None
                if a.bench == "mib":
                    halt = json.load(open(os.path.join(d, "answer_timestamp.json")))["answer_start_timestamp"]
                try:
                    res = await simulate(words, ctl, tiers, speaker, canned, halt_after=halt, end_time=dur)
                except Exception as e:
                    print(sid, out_name, "ERROR", repr(e)[:300], flush=True)
                    continue
                sf.write(os.path.join(od, out_name), render(res["segments"], speaker, dur + res["shift"], exact=a.bench == "fdb"), OUT_SR)
                if a.bench == "mib":
                    padded_input(wav, res["shifted_words"], words, os.path.join(od, "padded_input.wav"))
                sim_name = "sim.json" if out_name == "output.wav" else f"sim_{stem}.json"
                json.dump(dict(segments=res["segments"], events=res["events"], n_words=len(words), shift=res["shift"]),
                          open(os.path.join(od, sim_name), "w"), indent=1, default=str)
                print(sid, out_name, len(words), "words,", len(res["segments"]), "segments:",
                      [(round(x["start"], 2), x["kind"]) for x in res["segments"]][:6], flush=True)

    await asyncio.gather(*(one(d) for d in dirs))
    print("DONE", out_root)


if __name__ == "__main__":
    asyncio.run(main())
