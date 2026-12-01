#!/bin/bash
# DDM2HARDI (Archive/DDM2HARDI/PREREGISTRATION.md): DDM2 as published on Stanford HARDI150, then the fidelity checks.
cd "$(dirname "$0")/../.."
export KMP_DUPLICATE_LIB_OK=TRUE PYTHONIOENCODING=utf-8
PY=C:/ProgramData/anaconda3/python.exe; F=baselines/ddm2_faithful.py
R=runs/hardi; Q=$R/queue_hardi.log; L=$R/logs; mkdir -p $L; O=$R/DDM2F_nb_s101
log() { echo "[$(date +'%m-%d %H:%M:%S')] $*" >> $Q; }
step() {
  local name=$1 test=$2; shift 2
  if eval "$test"; then log "SKIP $name (done)"; return 0; fi
  if ls $R/failed_* >/dev/null 2>&1; then log "STOPPED: a failed_* marker exists"; exit 1; fi
  while [ -f runs/pro1/gpu.busy ] || [ -f runs/pro1/gpu.hold ]; do sleep 60; done
  touch runs/pro1/gpu.busy; log "START $name"; t0=$(date +%s)
  "$@" > $L/$name.txt 2>&1; rc=$?
  rm -f runs/pro1/gpu.busy
  if [ $rc -eq 0 ] && eval "$test"; then log "DONE $name in $(( ($(date +%s) - t0) / 60 )) min"
  else log "FAILED $name (rc $rc)"; touch $R/failed_$name; log "STOPPED"; exit 1; fi
}
log "queue start"
step s1 "test -f $O/stage1/ckpt/s1_010000.pkl" $PY $F stage1 --variant nb --outdir $O --datasets hardi150
step s3 "test -f $O/stage3/ckpt/s3_100000.pkl" $PY $F stage3 --variant nb --outdir $O --datasets hardi150
step eval "test -f $R/fidelity/summary.json" $PY baselines/ddm2f_hardi.py eval
log "ALL_DONE"
