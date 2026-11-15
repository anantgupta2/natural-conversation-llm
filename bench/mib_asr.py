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


_long_model = None  # separate copy with local attention; switching one model back to full attention crashes NeMo


def transcribe_audio_file(audio_path, asr_model):
    global _long_model
    import soundfile as sf
    if sf.info(str(audio_path)).duration > LONG_S:
        if _long_model is None:
            import nemo.collections.asr as nemo_asr
            _long_model = nemo_asr.models.ASRModel.from_pretrained(model_name=asr.DEFAULT_MODEL).cuda()
            _long_model.change_attention_model("rel_pos_local_attn", [256, 256])
            _long_model.change_subsampling_conv_chunking_factor(1)
        asr_model = _long_model
    # no torch.cuda.empty_cache() here: it freed memory the CUDA-graph TDT decoder still used (illegal memory access)
    return _orig(audio_path, asr_model)


asr.transcribe_audio_file = transcribe_audio_file

if __name__ == "__main__":
    sys.exit(asr.main(sys.argv[1:]))
