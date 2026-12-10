#!/usr/bin/env bash
# PRO3 Amendment 1 (Archive/PRO3/PREREGISTRATION.md): learning curve, 10 and 20 training exams, seeds 101/102, ours'
# flags (capped ladder, 6,000 iterations), each followed by scoring at 1000..6000 on val + test. Same job format as
# queue_pro3.sh; one job at a time; resumable (a job is skipped when its output exists). Log: runs/pro3/queue_pro3_lc.log.
set -u
export KMP_DUPLICATE_LIB_OK=TRUE PYTHONIOENCODING=utf-8
PY="C:/ProgramData/anaconda3/python.exe -u"
R=runs/pro3; Q=$R/queue_pro3_lc.log; IT=6000
log() { echo "[$(date +'%m-%d %H:%M:%S')] $*" >> $Q; }
NAME=(); DEP=(); DONE=(); CMD=()
add() { NAME+=("$1"); DEP+=("$2"); DONE+=("$3"); CMD+=("$4"); }
trained() { echo "grep -q 'DONE' $1/foldall/train.log"; }
score() {
  local run=$1 nm=$2
  for it in 1000 2000 3000 4000 5000 6000; do for g in val test; do
    local O=$R/scores/$g/${nm}_it$(printf %04d $it)
    add score_${g}_${nm}_it$it "$(trained $run)" "test -f $O/neff.csv" "$PY prostate/pro1.py model --run $run --kind slab --iter $it --group $g --out $O"
  done; done
}
SO="$PY baselines/slab_ours.py train --mode subm --slab 2 --aug --data-on-cpu --ladder-cap"
for n in 10 20; do for s in 101 102; do
  run=$R/OURS_LC${n}_s$s
  add train_OURS_LC${n}_s$s "" "$(trained $run)" "$SO --seed $s --iters $IT --outdir $run --datasets $(cat runs/pro2/train_ids_lc$n.txt)"
  score $run OURS_LC${n}_s$s
done; done

run_queue() {
  log "queue start ($1): ${#NAME[@]} jobs"
  while :; do
    pending=0; ran=0; nf=0
    for i in "${!NAME[@]}"; do
      eval "${DONE[$i]}" 2>/dev/null && continue
      pending=$((pending + 1))
      [ -f $R/failed_${NAME[$i]} ] && { nf=$((nf + 1)); continue; }
      [ -n "${DEP[$i]}" ] && ! eval "${DEP[$i]}" 2>/dev/null && continue
      touch $R/gpu.busy; log "START ${NAME[$i]}"; t0=$(date +%s)
      if eval "${CMD[$i]}" > $R/last_job.out 2>&1 && eval "${DONE[$i]}"; then
        log "DONE ${NAME[$i]} in $(( ($(date +%s) - t0) / 60 )) min"
      else
        log "FAILED ${NAME[$i]} (see $R/failed_${NAME[$i]})"; cp $R/last_job.out $R/failed_${NAME[$i]}
      fi
      rm -f $R/gpu.busy; ran=1; break
    done
    [ $pending -eq 0 ] && { log "ALL_DONE ($1)"; return 0; }
    [ $pending -eq $nf ] && { log "STOPPED ($1): only failed jobs left"; exit 1; }
    [ $ran -eq 0 ] && { log "STOPPED ($1): pending jobs blocked by failed dependencies"; exit 1; }
  done
}
trap 'rm -f $R/gpu.busy' EXIT
run_queue lc
log "ALL_DONE"
