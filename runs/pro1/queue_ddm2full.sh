#!/bin/bash
# PRO1 Amendment 8 (exploratory): DDM2 with the official stage-III budget, seed 101. Waits for queue_ddm2off_a7 to
# finish (ALL_DONE); stops if it failed. One GPU job at a time; resumable; a step counts as done only if its output exists.
cd "$(dirname "$0")/../.."
export KMP_DUPLICATE_LIB_OK=TRUE PYTHONIOENCODING=utf-8
PY=C:/ProgramData/anaconda3/python.exe
R=runs/pro1; Q=$R/queue_ddm2full.log; L=$R/logs_ddm2full; mkdir -p $L
IDS=$(cat $R/train_ids.txt)
log() { echo "[$(date +'%m-%d %H:%M:%S')] $*" >> $Q; }
step() {  # name, done-test, command...
  local name=$1 test=$2; shift 2
  if eval "$test"; then log "SKIP $name (done)"; return 0; fi
  while [ -f $R/cpu.busy ] || [ -f $R/gpu.busy ] || [ -f $R/gpu.hold ]; do sleep 60; done
  touch $R/gpu.busy; log "START $name"; t0=$(date +%s)
  "$@" > $L/$name.txt 2>&1; rc=$?
  rm -f $R/gpu.busy
  if [ $rc -eq 0 ] && eval "$test"; then log "DONE $name in $(( ($(date +%s) - t0) / 60 )) min"
  else log "FAILED $name (rc $rc)"; touch $R/failed_$name; log "STOPPED"; exit 1; fi
}
log "queue start; waiting for queue_ddm2off_a7 ALL_DONE"
until grep -qs ALL_DONE $R/queue_ddm2off_a7.log; do
  if ls $R/failed_* >/dev/null 2>&1; then log "STOPPED: a failed_* marker exists"; exit 1; fi
  sleep 120
done
S=101; RUN=$R/DDM2FULL_s$S
step train_s$S "grep -qs 'DONE stage3' $RUN/stage3/train.log" \
  $PY baselines/ddm2_off_full.py --stage1-run $R/DDM2_s$S --seed $S --outdir $RUN --datasets $IDS
for it in 100000 20000 50000; do
  O=$R/scores/val/DDM2FULL_s${S}_it$(printf %06d $it)
  step val_it$it "test -f $O/neff.csv" $PY baselines/ddm2_off.py pro1 --run $RUN --iter $it --group val --every 3 --out $O
done
step select "test -f $R/selection_ddm2full.json" $PY prostate/pro1_select_ddm2full.py
for it in $(cat $R/ddm2full_test_iters_s$S.txt); do
  O=$R/scores/test/DDM2FULL_s${S}_it$(printf %06d $it)
  step test_it$it "test -f $O/neff.csv" $PY baselines/ddm2_off.py pro1 --run $RUN --iter $it --group test --out $O
done
log "ALL_DONE"
