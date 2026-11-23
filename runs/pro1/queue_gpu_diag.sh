#!/usr/bin/env bash
# PRO1_DIAG (Archive/PRO1_DIAG/PREREGISTRATION.md): D1 ours with uniform m (train + validation scoring), D2 DDM2
# stage-I / 4-sample diagnostic. Waits for the PRO1 test scoring (queue_gpu_test.log ALL_DONE / STOPPED). Same rules as
# queue_gpu.sh (GPU window, cpu.busy, gpu.hold). Log: runs/pro1/queue_gpu_diag.log.
set -u
export KMP_DUPLICATE_LIB_OK=TRUE
PY="C:/ProgramData/anaconda3/python.exe -u"
R=runs/pro1; Q=$R/queue_gpu_diag.log; IDS=$(cat $R/train_ids.txt)
G0=${GPU_FROM:-09:00}; G1=${GPU_TO:-18:00}
log() { echo "[$(date +'%m-%d %H:%M:%S')] $*" >> $Q; }
NAME=(); EST=(); DEP=(); DONE=(); CMD=()
add() { NAME+=("$1"); EST+=("$2"); DEP+=("$3"); DONE+=("$4"); CMD+=("$5"); }
U=$R/OURS_UNI_s101
add OURS_UNI_s101 90 "" "grep -q 'DONE' $U/foldall/train.log" \
    "$PY baselines/slab_ours_mdist.py train --m-dist uniform --mode subm --slab 2 --aug --seed 101 --data-on-cpu --outdir $U --datasets $IDS"
for it in 3000 500 1000 1500 2000 2500; do
  O=$R/scores/val/OURS_UNI_s101_it$(printf %04d $it)
  add score_val_OURS_UNI_s101_it$it 15 "grep -q 'DONE' $U/foldall/train.log" "test -f $O/neff.csv" \
      "$PY prostate/pro1.py model --run $U --kind slab --iter $it --group val --out $O"
done
O=$R/diag/DDM2_s101_it1000
add diag_DDM2_s101_it1000 120 "" "test -f $O/avg4/neff.csv" \
    "$PY prostate/pro1_ddm2_diag.py --run $R/DDM2_s101 --iter 1000 --official $R/scores/val/DDM2_s101_it1000 --out $O"
until grep -qE "ALL_DONE|STOPPED" $R/queue_gpu_test.log 2>/dev/null; do sleep 120; done
log "PRO1 test scoring ended: $(grep -E 'ALL_DONE|STOPPED' $R/queue_gpu_test.log | tail -1)"
trap 'rm -f $R/gpu.busy' EXIT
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
