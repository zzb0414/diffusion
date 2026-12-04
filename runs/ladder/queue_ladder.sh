#!/usr/bin/env bash
# LADDER GPU queue (Archive/LADDER/PREREGISTRATION.md): T1 (ASL, decisive), T-CAP (prostate), T4 (ASL coil shift),
# T2 (prostate, 2 exams), T3 (prostate, 6000 iterations). One job at a time; waits for PRO2 queue B's GPU part.
# Resumable: a job is skipped when its output exists. Log: runs/ladder/queue_ladder.log.
set -u
export KMP_DUPLICATE_LIB_OK=TRUE PYTHONIOENCODING=utf-8
PY="C:/ProgramData/anaconda3/python.exe -u"
R=runs/ladder; Q=$R/queue_ladder.log; mkdir -p $R
log() { echo "[$(date +'%m-%d %H:%M:%S')] $*" >> $Q; }
NAME=(); DEP=(); DONE=(); CMD=()
add() { NAME+=("$1"); DEP+=("$2"); DONE+=("$3"); CMD+=("$4"); }
trained() { echo "grep -q 'DONE' $1/foldall/train.log"; }
PIDS=$(cat runs/pro1/train_ids.txt)
FLAG() { case $1 in L) echo "";; NL) echo "--p-raw 1";; CAP) echo "--ladder-cap";; esac; }
pscore() {   # pscore <run> <name> <iters...>: prostate scoring on val + test
  local run=$1 nm=$2; shift 2
  for it in "$@"; do for g in val test; do
    local O=$R/scores/$g/${nm}_it$(printf %04d $it)
    add score_${g}_${nm}_it$it "$(trained $run)" "test -f $O/neff.csv" \
      "$PY prostate/pro1.py model --run $run --kind slab --iter $it --group $g --out $O"
  done; done
}
aeval() {    # aeval <run>: ASL scoring of subject C at it3000
  add eval_$(basename $1) "$(trained $1)" "test -f $1/eval_it3000/neff.csv" \
    "$PY baselines/slab_ours.py eval --run $1 --iter 3000 --datasets 9 10 --out $1/eval_it3000"
}

# smoke: 50 iterations of CAP on ASL and on prostate
SM=runs/ladder_smoke
add smoke_asl "" "$(trained $SM/asl)" "$PY baselines/slab_ours.py train --mode subm --slab 2 --aug --seed 101 --iters 50 --ladder-cap --outdir $SM/asl --datasets 1 3 5 6 8 11 12"
add smoke_pro "" "$(trained $SM/pro)" "$PY baselines/slab_ours.py train --mode subm --slab 2 --aug --seed 101 --iters 50 --ladder-cap --data-on-cpu --outdir $SM/pro --datasets $PIDS"
SMOKES="$(trained $SM/asl) && $(trained $SM/pro)"

# T1: ASL, train A, B, D (both coils), test C
for s in 101 102; do for arm in L NL CAP; do
  run=$R/T1_${arm}_s$s
  add train_T1_${arm}_s$s "$SMOKES" "$(trained $run)" "$PY baselines/slab_ours.py train --mode subm --slab 2 --aug --seed $s $(FLAG $arm) --outdir $run --datasets 1 3 5 6 8 11 12"
  aeval $run
done; done
# T-CAP: prostate, full training set, every checkpoint
for s in 101 102; do
  run=$R/TCAP_CAP_s$s
  add train_TCAP_CAP_s$s "$SMOKES" "$(trained $run)" "$PY baselines/slab_ours.py train --mode subm --slab 2 --aug --seed $s --data-on-cpu --ladder-cap --outdir $run --datasets $PIDS"
  pscore $run TCAP_CAP_s$s 3000 500 1000 1500 2000 2500
done
# T4: ASL coil shift, train coil1 of A, B, D
for s in 101 102; do for arm in L NL CAP; do
  run=$R/T4_${arm}_s$s
  add train_T4_${arm}_s$s "$SMOKES" "$(trained $run)" "$PY baselines/slab_ours.py train --mode subm --slab 2 --aug --seed $s $(FLAG $arm) --outdir $run --datasets 1 5 6 11"
  aeval $run
done; done
# T2: prostate, 2 training exams
for s in 101 102; do for arm in L NL CAP; do
  run=$R/T2_${arm}_s$s
  add train_T2_${arm}_s$s "$SMOKES" "$(trained $run)" "$PY baselines/slab_ours.py train --mode subm --slab 2 --aug --seed $s --data-on-cpu $(FLAG $arm) --outdir $run --datasets P041x P041y P041z P043x P043y P043z"
  pscore $run T2_${arm}_s$s 3000
done; done
# T3: prostate, L at 6000 iterations
for s in 101 102; do
  run=$R/T3_L_s$s
  add train_T3_L_s$s "$SMOKES" "$(trained $run)" "$PY baselines/slab_ours.py train --mode subm --slab 2 --aug --seed $s --data-on-cpu --iters 6000 --outdir $run --datasets $PIDS"
  pscore $run T3_L_s$s 6000
done

until grep -qE "ALL_DONE|STOPPED" runs/pro2/queue_pro2_b.log 2>/dev/null && [ ! -f runs/pro2/gpu.busy ]; do sleep 60; done
trap 'rm -f $R/gpu.busy' EXIT
log "queue start: ${#NAME[@]} jobs"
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
  [ $pending -eq 0 ] && { log "ALL_DONE"; exit 0; }
  [ $pending -eq $nf ] && { log "STOPPED: only failed jobs left"; exit 1; }
  [ $ran -eq 0 ] && { log "STOPPED: pending jobs blocked by failed dependencies"; exit 1; }
done
