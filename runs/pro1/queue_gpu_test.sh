#!/usr/bin/env bash
# PRO1 test scoring (2026-11-23): the checkpoints selected on validation (runs/pro1/selection.json; prostate/pro1_select.py)
# plus the as-published last checkpoints. The set is the same under either handling of the few a = 9 slices whose
# n_eff is undefined (a decision pending with the user), so it can run before that decision. Scoring only: no test
# result is read here. Same rules as queue_gpu.sh (GPU window, cpu.busy, gpu.hold, resumable).
# Log: runs/pro1/queue_gpu_test.log.
set -u
export KMP_DUPLICATE_LIB_OK=TRUE
PY="C:/ProgramData/anaconda3/python.exe -u"
R=runs/pro1; Q=$R/queue_gpu_test.log
G0=${GPU_FROM:-09:00}; G1=${GPU_TO:-18:00}
log() { echo "[$(date +'%m-%d %H:%M:%S')] $*" >> $Q; }
trap 'rm -f $R/gpu.busy' EXIT
NAME=(); EST=(); DEP=(); DONE=(); CMD=()
add() { NAME+=("$1"); EST+=("$2"); DEP+=("$3"); DONE+=("$4"); CMD+=("$5"); }
for job in OURS_s101:3000 OURS_s102:3000 CDL_SHUF_s101:3000 CDL_SHUF_s102:3000 PER_s101:3000 PER_s102:3000 \
           DDM2_s101:1000 DDM2_s101:3000 DDM2_s102:500 DDM2_s102:3000; do
  run=${job%%:*}; it=${job##*:}; O=$R/scores/test/${run}_it$(printf %04d $it)
  case $run in
    OURS*) c="$PY prostate/pro1.py model --run $R/$run --kind slab --iter $it --group test --out $O"; e=20 ;;
    CDL*)  c="$PY prostate/pro1.py model --run $R/$run --kind cdl --iter $it --group test --out $O"; e=25 ;;
    PER*)  c="$PY prostate/pro1_per.py model --run $R/$run --iter $it --group test --out $O"; e=15 ;;
    DDM2*) c="$PY prostate/pro1.py ddm2 --run $R/$run --iter $it --group test --out $O"; e=40 ;;
  esac
  add score_test_${run}_it$it $e "" "test -f $O/neff.csv" "$c"
done
mins() { echo $((10#${1%%:*} * 60 + 10#${1##*:})); }
fits() { local t; t=$(mins "$(date +%H:%M)"); [ "$t" -ge "$(mins $G0)" ] && [ $((t + $1)) -le "$(mins $G1)" ]; }
log "queue start: ${#NAME[@]} jobs, GPU window $G0-$G1"
while :; do
  pending=0; ran=0; nf=0
  for i in "${!NAME[@]}"; do
    eval "${DONE[$i]}" 2>/dev/null && continue
    pending=$((pending + 1))
    [ -f $R/failed_${NAME[$i]} ] && { nf=$((nf + 1)); continue; }
    [ -n "${DEP[$i]}" ] && ! eval "${DEP[$i]}" 2>/dev/null && continue
    [ -f $R/gpu.hold ] && continue                # pause switch: no new job while runs/pro1/gpu.hold exists
    fits "${EST[$i]}" || continue
    [ -f $R/cpu.busy ] && continue
    touch $R/gpu.busy; log "START ${NAME[$i]} (est ${EST[$i]} min)"; t0=$(date +%s)
    if eval "${CMD[$i]}" > $R/last_gpu_job.out 2>&1 && eval "${DONE[$i]}"; then
      log "DONE ${NAME[$i]} in $(( ($(date +%s) - t0) / 60 )) min"
    else
      log "FAILED ${NAME[$i]} (see $R/last_gpu_job.out; marker $R/failed_${NAME[$i]})"; cp $R/last_gpu_job.out $R/failed_${NAME[$i]}
    fi
    rm -f $R/gpu.busy; ran=1; break
  done
  [ $pending -eq 0 ] && { log "ALL_DONE"; exit 0; }
  [ $pending -eq $nf ] && { log "STOPPED: only failed jobs left"; exit 1; }
  [ $ran -eq 0 ] && sleep 60
done
