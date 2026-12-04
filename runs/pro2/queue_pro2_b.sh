#!/usr/bin/env bash
# PRO2 queue B (GPU, after queue A's ALL_DONE): per-fold selection, the walk decoder at ours' selected checkpoints
# (ANC seeds 101/102, ODE seed 101; val + test), secondary-metric configurations, GPU secondary outputs.
# Sequential, resumable (each step skipped if its output exists); stops at the first failure. Log: queue_pro2_b.log.
set -u
export KMP_DUPLICATE_LIB_OK=TRUE PYTHONIOENCODING=utf-8
PY="C:/ProgramData/anaconda3/python.exe -u"
R=runs/pro2; Q=$R/queue_pro2_b.log; S=$R/secondary
log() { echo "[$(date +'%m-%d %H:%M:%S')] $*" >> $Q; }
step() {   # step <name> <done test> <command>
  eval "$2" 2>/dev/null && return 0
  touch $R/gpu.busy; log "START $1"; t0=$(date +%s)
  if eval "$3" > $R/last_b_job.out 2>&1 && eval "$2"; then log "DONE $1 in $(( ($(date +%s) - t0) / 60 )) min"; rm -f $R/gpu.busy
  else log "FAILED $1 (see $R/failed_b_$1)"; cp $R/last_b_job.out $R/failed_b_$1; rm -f $R/gpu.busy; log "STOPPED"; exit 1; fi
}
until grep -qE "ALL_DONE|STOPPED" $R/queue_pro2_gpu.log 2>/dev/null; do sleep 300; done
grep -q ALL_DONE $R/queue_pro2_gpu.log || { log "queue A did not finish (STOPPED): not starting"; exit 1; }
log "queue B start"
step select "test -f $R/selection.json" "$PY prostate/pro2.py select"
while read s c; do
  it=$(printf %04d $c)
  for g in val test; do
    step walk_ANC_s${s}_it${it}_$g "test -f $R/scores/$g/OURS_ANC_s${s}_it$it/neff.csv" \
      "$PY prostate/pro2.py walk --run runs/pro1/OURS_s$s --iter $c --group $g --eta 1 --out $R/scores/$g/OURS_ANC_s${s}_it$it"
    [ "$s" = 101 ] && step walk_ODE_s${s}_it${it}_$g "test -f $R/scores/$g/OURS_ODE_s${s}_it$it/neff.csv" \
      "$PY prostate/pro2.py walk --run runs/pro1/OURS_s$s --iter $c --group $g --eta 0 --out $R/scores/$g/OURS_ODE_s${s}_it$it"
  done
done < $R/walk_plan.txt
step configs "test -f $S/configs.json" "$PY prostate/pro2_secondary.py configs"
for ma in "REF 1" "REF 6" "REF 11" "AVG 1" "AVG 6" "OURS 1" "OURS 6" "PER 1" "PER 6" \
          "CDL_SHUF 1" "CDL_SHUF 6" "OURS_UNI 1" "OURS_UNI 6" "OURS_PD 1" "OURS_PD 6" "OURS_PR 1" "OURS_PR 6" \
          "OURS_NL 1" "OURS_NL 6" "OURS_TK1 1" "OURS_TK1 6" "OURS_ANC 1" "OURS_ODE 1" "DDM2F 1"; do
  set -- $ma
  step sec_$1_a$2 "test -f $S/$1_a$2/DONE" "$PY prostate/pro2_secondary.py outputs --method $1 --a $2"
done
# a = 11 (N - a = 1): noise matching per PRO2 Amendment 3; runs only once the amendment is committed (a11_go marker)
if [ -f $R/a11_go ]; then
  for m in AVG OURS DDM2F; do step sec_${m}_a11 "test -f $S/${m}_a11/DONE" "$PY prostate/pro2_secondary.py outputs --method $m --a 11"; done
else
  log "a = 11 secondary outputs (AVG, OURS, DDM2F) deferred: Amendment 3 pending"
fi
log "ALL_DONE (GPU part); BM4D secondary outputs run in queue C at night"
