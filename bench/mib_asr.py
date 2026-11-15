"""Run MIB's own ASR CLI (same args as `python -m mib_eval.asr`), with one change for very long audio.

Parakeet's full attention runs out of memory on clips of tens of minutes (zero-shot Laya answers at nearly every
pause, and MIB's halt protocol stretches a 76 s clip to 23-64 min). Files longer than LONG_S are transcribed
with local attention, NeMo's documented setting for long audio; shorter files use the unchanged default model.
"""
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party", "mib"))
from mib_eval import asr  # noqa: E402

LONG_S = 600.0
_orig = asr.transcribe_audio_file


def transcribe_audio_file(audio_path, asr_model):
    import soundfile as sf, torch
    long = sf.info(str(audio_path)).duration > LONG_S
    if long:
        asr_model.change_attention_model("rel_pos_local_attn", [256, 256])
        asr_model.change_subsampling_conv_chunking_factor(1)
    try:
        return _orig(audio_path, asr_model)
    finally:
        if long:
            asr_model.change_attention_model("rel_pos")
            asr_model.change_subsampling_conv_chunking_factor(-1)
        torch.cuda.empty_cache()


asr.transcribe_audio_file = transcribe_audio_file

if __name__ == "__main__":
    sys.exit(asr.main(sys.argv[1:]))
