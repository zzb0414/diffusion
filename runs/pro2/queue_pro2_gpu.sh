#!/usr/bin/env bash
# PRO2 GPU queue A (Archive/PRO2/PREREGISTRATION.md): Part 1 scoring of the missing test checkpoints, then the Part 2
# ablation trainings and Part 3 learning-curve trainings, each followed by scoring on val + test (all checkpoints).
# Continuous (no CPU jobs alongside; user 2026-12-02). One job at a time (runs/pro2/gpu.busy).
# Resumable: a job is skipped when its output exists. Log: runs/pro2/queue_pro2_gpu.log.
# Selection, the walk decoder (AB-DEC) and the secondary metrics follow in a separate queue after ALL_DONE here.
set -u
export KMP_DUPLICATE_LIB_OK=TRUE PYTHONIOENCODING=utf-8
PY="C:/ProgramData/anaconda3/python.exe -u"
R1=runs/pro1; R=runs/pro2; Q=$R/queue_pro2_gpu.log; IDS=$(cat $R1/train_ids.txt)
log() { echo "[$(date +'%m-%d %H:%M:%S')] $*" >> $Q; }
NAME=(); DEP=(); DONE=(); CMD=()
add() { NAME+=("$1"); DEP+=("$2"); DONE+=("$3"); CMD+=("$4"); }
trained() { echo "grep -q 'DONE' $1/foldall/train.log"; }
score() {   # score <run dir> <run name> <kind: slab|cdl|per> <group> <iters...>
  local run=$1 nm=$2 kind=$3 g=$4; shift 4
  for it in "$@"; do
    local O=$R/scores/$g/${nm}_it$(printf %04d $it)
    if [ "$kind" = per ]; then c="$PY prostate/pro1_per.py model --run $run --iter $it --group $g --out $O"
    else c="$PY prostate/pro1.py model --run $run --kind $kind --iter $it --group $g --out $O"; fi
    add score_${g}_${nm}_it$it "$(trained $run)" "test -f $O/neff.csv" "$c"
  done
}

# Part 1: test scores of every checkpoint not yet scored on test (PRO1 scored only it3000 there)
for s in 101 102; do
  score $R1/OURS_s$s OURS_s$s slab test 500 1000 1500 2000 2500
  score $R1/PER_s$s PER_s$s per test 500 1000 1500 2000 2500
  score $R1/CDL_SHUF_s$s CDL_SHUF_s$s cdl test 500 1000 1500 2000 2500
done
score $R1/OURS_UNI_s101 OURS_UNI_s101 slab test 500 1000 1500 2000 2500 3000

# smoke: 50 iterations of each new training variant on the prostate data
SM=runs/pro2_smoke
for v in "PD:--param direct" "PR:--param residual" "NL:--p-raw 1" "TK1:--target-k 1"; do
  n=${v%%:*}; f=${v#*:}
  add smoke_$n "" "$(trained $SM/$n)" "$PY baselines/slab_ours.py train --mode subm --slab 2 --aug --seed 101 --data-on-cpu --iters 50 $f --outdir $SM/$n --datasets $IDS"
done
SMOKES="$(trained $SM/PD) && $(trained $SM/PR) && $(trained $SM/NL) && $(trained $SM/TK1)"

# Part 2: ablation trainings (seeds 101, 102) + scoring
for s in 101 102; do
  for v in "PD:--param direct" "PR:--param residual" "NL:--p-raw 1" "TK1:--target-k 1"; do
    n=${v%%:*}; f=${v#*:}; run=$R/OURS_${n}_s$s
    add train_OURS_${n}_s$s "$SMOKES" "$(trained $run)" "$PY baselines/slab_ours.py train --mode subm --slab 2 --aug --seed $s --data-on-cpu $f --outdir $run --datasets $IDS"
    score $run OURS_${n}_s$s slab val 500 1000 1500 2000 2500 3000
    score $run OURS_${n}_s$s slab test 500 1000 1500 2000 2500 3000
  done
done
run=$R/OURS_UNI_s102
add train_OURS_UNI_s102 "" "$(trained $run)" "$PY baselines/slab_ours_mdist.py train --m-dist uniform --mode subm --slab 2 --aug --seed 102 --data-on-cpu --outdir $run --datasets $IDS"
score $run OURS_UNI_s102 slab val 500 1000 1500 2000 2500 3000
score $run OURS_UNI_s102 slab test 500 1000 1500 2000 2500 3000

# Part 3: learning curve (5, 10, 20 training exams; 38 = OURS)
for s in 101 102; do
  for n in 05 10 20; do
    run=$R/OURS_LC${n}_s$s
    add train_OURS_LC${n}_s$s "" "$(trained $run)" "$PY baselines/slab_ours.py train --mode subm --slab 2 --aug --seed $s --data-on-cpu --outdir $run --datasets $(cat $R/train_ids_lc$n.txt)"
    score $run OURS_LC${n}_s$s slab val 500 1000 1500 2000 2500 3000
    score $run OURS_LC${n}_s$s slab test 500 1000 1500 2000 2500 3000
  done
done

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
    if eval "${CMD[$i]}" > $R/last_gpu_job.out 2>&1 && eval "${DONE[$i]}"; then
      log "DONE ${NAME[$i]} in $(( ($(date +%s) - t0) / 60 )) min"
    else
      log "FAILED ${NAME[$i]} (see $R/failed_${NAME[$i]})"; cp $R/last_gpu_job.out $R/failed_${NAME[$i]}
    fi
    rm -f $R/gpu.busy; ran=1; break
  done
  [ $pending -eq 0 ] && { log "ALL_DONE"; exit 0; }
  [ $pending -eq $nf ] && { log "STOPPED: only failed jobs left"; exit 1; }
  [ $ran -eq 0 ] && { log "STOPPED: pending jobs blocked by failed dependencies"; exit 1; }
done
