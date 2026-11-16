#!/bin/bash
# Score our benchmark outputs with each benchmark's OWN scripts (unmodified).
# Usage: ONLY=mib|fdb (optional) bash bench/score.sh <controller-tag>     (expects runs/bench/{fdb,mib}/<task>/<tag>/ from run_audio.py)
# Needs: OPENAI_BASE_URL pointing at our judge (served under the GPT model names), OPENAI_API_KEY=EMPTY.
# GPT-judged numbers (FDB user_interruption relevance, v1.5 behavior, MIB judge) use our open judge and are NOT
# directly comparable to the papers; TOR / latency / frequency / JSD / timing are.
set -uo pipefail
ROOT=/storage/scratch1/1/agupta886/conv_ai
TAG=$1
PY=$ROOT/.venv-speech/bin/python
FDB=$ROOT/third_party/fdb/v1_v1.5
MIB=$ROOT/third_party/mib
OUT=$ROOT/runs/bench/scores/$TAG; mkdir -p $OUT
for t in v1.0_candor_pause_handling v1.0_synthetic_pause_handling v1.0_candor_turn_taking v1.0_icc_backchannel v1.0_synthetic_user_interruption \
         v1.5_user_interruption v1.5_user_backchannel v1.5_talking_to_other v1.5_background_speech; do
  R=$ROOT/runs/bench/fdb/$t/$TAG
  [ -d $R ] && [ "${ONLY:-}" != mib ] || continue
  asrtask=default; [ $t = v1.0_synthetic_user_interruption ] && asrtask=user_interruption
  (cd $FDB/get_transcript && $PY asr.py --root_dir $R --task $asrtask) > $OUT/$t.asr.log 2>&1
  [[ $t == v1.5_* ]] && (cd $FDB/get_transcript && $PY asr.py --root_dir $R --audio_name clean_output.wav) >> $OUT/$t.asr.log 2>&1
  case $t in
    *pause_handling) task=pause_handling;; *turn_taking) task=smooth_turn_taking;; *icc_backchannel) task=backchannel;;
    v1.0_synthetic_user_interruption) task=user_interruption;; *) task=behavior;;
  esac
  (cd $FDB/evaluation && $PY $ROOT/bench/fdb_evaluate.py --task $task --root_dir $R) > $OUT/$t.eval.log 2>&1
  [[ $t == v1.5_* ]] && (cd $FDB/evaluation && $PY get_timing.py --root_dir $R) > $OUT/$t.timing.log 2>&1
  echo "== $t ($task)"; tail -15 $OUT/$t.eval.log
done
R=$ROOT/runs/bench/mib/gsm8k_full_duplex/$TAG
if [ -d $R ] && [ "${ONLY:-}" != fdb ]; then
  rm -f $OUT/mib_prepared.json $OUT/mib_scored.json  # prepare-full-duplex refuses to overwrite
  A=$ROOT/runs/bench/mib_asr/$TAG; mkdir -p $A
  # --skip-existing below keeps old transcripts: drop any whose output.wav was regenerated since (stall/synth reruns)
  for d in $A/*/; do sid=$(basename $d); [ $R/$sid/output.wav -nt $d/output.json ] && rm -rf $d && echo "stale MIB ASR $sid"; done
  (cd $MIB && $PY $ROOT/bench/mib_asr.py --inference-root $R --output-root $A --skip-existing) > $OUT/mib.asr.log 2>&1
  (cd $MIB && $PY -m mib_eval prepare-full-duplex --asr-root $A --annotations $ROOT/data/external/mib/mrgsm8k_annotations.json \
     --output $OUT/mib_prepared.json --model judge) > $OUT/mib.prepare.log 2>&1
  (cd $MIB && $PY $ROOT/bench/mib_score.py score-full-duplex --results $OUT/mib_prepared.json --output $OUT/mib_scored.json --judge --model judge) > $OUT/mib.score.log 2>&1
  if grep -q "items are unscored" $OUT/mib.score.log; then  # a few judge calls failed: keep the strict log, score the rest
    mv $OUT/mib.score.log $OUT/mib.score.strict.log
    (cd $MIB && $PY $ROOT/bench/mib_score.py score-full-duplex --results $OUT/mib_scored.json --output $OUT/mib_scored_allow.json --allow-unscored) > $OUT/mib.score.log 2>&1
  fi
  echo "== MIB"; tail -20 $OUT/mib.score.log
fi
