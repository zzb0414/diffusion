#!/bin/bash
# Amendment 7 (2026-11-24): test checkpoints from ddm2off_test_iters_a7_s<seed>.txt (r = 1 ties scored with 3000).
# Aligned DDM2 (baselines/ddm2_off.py; PRO1 Amendment 6, BASE3 Amendment 2). User 2026-11-23: run tonight (no CPU
# jobs queued). One GPU job at a time; gpu.busy marker; resumable (finished outputs are skipped); a step counts as done
# only if its output exists. Log: runs/pro1/queue_ddm2off_a7.log.
cd "$(dirname "$0")/../.."
export KMP_DUPLICATE_LIB_OK=TRUE PYTHONIOENCODING=utf-8
PY=C:/ProgramData/anaconda3/python.exe
R=runs/pro1; Q=$R/queue_ddm2off_a7.log; L=$R/logs_ddm2off; mkdir -p $L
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
log "queue start"
for s in 101 102; do
  step train_pro1_s$s "grep -qs 'DONE stage3' $R/DDM2OFF_s$s/stage3/train.log" \
    $PY baselines/ddm2_off.py train --stage1-run $R/DDM2_s$s --seed $s --data-on-cpu --outdir $R/DDM2OFF_s$s --datasets $IDS
done
for s in 101 102; do
  step train_asl_s$s "grep -qs 'DONE stage3' runs/base3/DDM2OFF_s$s/stage3/train.log" \
    $PY baselines/ddm2_off.py train --stage1-run runs/ddm2cur/s$s --seed $s --data-on-cpu --outdir runs/base3/DDM2OFF_s$s --datasets 1 5
done
for it in 3000 500 1000 1500 2000 2500; do
  for s in 101 102; do
    O=$R/scores/val/DDM2OFF_s${s}_it$(printf %04d $it)
    step val_s${s}_it$it "test -f $O/neff.csv" \
      $PY baselines/ddm2_off.py pro1 --run $R/DDM2OFF_s$s --iter $it --group val --every 3 --out $O
  done
done
step select "test -f $R/selection_ddm2off.json" $PY prostate/pro1_select_ddm2off.py
for s in 101 102; do
  for it in $(cat $R/ddm2off_test_iters_a7_s$s.txt); do
    O=$R/scores/test/DDM2OFF_s${s}_it$(printf %04d $it)
    step test_s${s}_it$it "test -f $O/neff.csv" \
      $PY baselines/ddm2_off.py pro1 --run $R/DDM2OFF_s$s --iter $it --group test --out $O
  done
done
for s in 101 102; do
  for it in 1000 2000 3000; do
    O=runs/base3/DDM2OFF_s$s/eval_it$it
    step asl_eval_s${s}_it$it "test -f $O/neff.csv" \
      $PY baselines/ddm2_off.py asl --run runs/base3/DDM2OFF_s$s --iter $it --datasets 6 8 --out $O
  done
done
log "ALL_DONE"
