#!/usr/bin/env bash
# PRO3 GPU queue (Archive/PRO3/PREREGISTRATION.md): capped ladder, 6,000 iterations. Phase 1: smoke tests, 20 trainings
# each followed by scoring at 1000..6000 on val + test, scoring of the full-ladder runs (LADDER T3). Phase 2 (after
# phase 1): selection, walk decoding of ours' selected checkpoints, secondary-metric outputs. The report is run by hand.
# One job at a time (runs/pro3/gpu.busy); nothing else on the machine meanwhile. Resumable: a job is skipped when its
# output exists. Log: runs/pro3/queue_pro3.log.
set -u
export KMP_DUPLICATE_LIB_OK=TRUE PYTHONIOENCODING=utf-8
PY="C:/ProgramData/anaconda3/python.exe -u"
R=runs/pro3; Q=$R/queue_pro3.log; IDS=$(cat runs/pro1/train_ids.txt); IT=6000; mkdir -p $R
log() { echo "[$(date +'%m-%d %H:%M:%S')] $*" >> $Q; }
NAME=(); DEP=(); DONE=(); CMD=()
add() { NAME+=("$1"); DEP+=("$2"); DONE+=("$3"); CMD+=("$4"); }
trained() { echo "grep -q 'DONE' $1/foldall/train.log"; }
score() {   # score <run dir> <run name> <kind: slab|cdl|per>: val + test at 1000..6000
  local run=$1 nm=$2 kind=$3
  for it in 1000 2000 3000 4000 5000 6000; do for g in val test; do
    local O=$R/scores/$g/${nm}_it$(printf %04d $it)
    if [ "$kind" = per ]; then c="$PY prostate/pro1_per.py model --run $run --iter $it --group $g --out $O"
    else c="$PY prostate/pro1.py model --run $run --kind $kind --iter $it --group $g --out $O"; fi
    add score_${g}_${nm}_it$it "$(trained $run)" "test -f $O/neff.csv" "$c"
  done; done
}
SO="$PY baselines/slab_ours.py train --mode subm --slab 2 --aug --data-on-cpu"
CAP="--ladder-cap"

# smoke: 50 iterations of every new flag combination on the prostate data
SM=runs/pro3_smoke
add smoke_cap_pd "" "$(trained $SM/PD)" "$SO --seed 101 --iters 50 $CAP --param direct --outdir $SM/PD --datasets $IDS"
add smoke_cap_tk1 "" "$(trained $SM/TK1)" "$SO --seed 101 --iters 50 $CAP --target-k 1 --outdir $SM/TK1 --datasets $IDS"
add smoke_cap_uni "" "$(trained $SM/UNI)" "$PY baselines/slab_ours_mdist.py train --m-dist uniform --mode subm --slab 2 --aug --data-on-cpu --seed 101 --iters 50 $CAP --outdir $SM/UNI --datasets $IDS"
add smoke_per_nl "" "$(trained $SM/PER)" "$PY baselines/slab_ours.py train --mode per --slab 2 --aug --data-on-cpu --seed 101 --iters 50 --p-raw 1 --outdir $SM/PER --datasets $IDS"
SMOKES="$(trained $SM/PD) && $(trained $SM/TK1) && $(trained $SM/UNI) && $(trained $SM/PER)"

# phase 1: trainings (seeds 101, 102) + scoring; ours and the primary competitor first
for s in 101 102; do
  run=$R/OURS_s$s;     add train_OURS_s$s "$SMOKES" "$(trained $run)" "$SO --seed $s --iters $IT $CAP --outdir $run --datasets $IDS"; score $run OURS_s$s slab
  run=$R/CDL_SHUF_s$s; add train_CDL_SHUF_s$s "$SMOKES" "$(trained $run)" "$PY baselines/cdlnet.py train --train shuf --slab 2 --seed $s --data-on-cpu --iters $IT --outdir $run --datasets $IDS"; score $run CDL_SHUF_s$s cdl
done
for s in 101 102; do
  for v in "PD:$CAP --param direct" "PR:$CAP --param residual" "TK1:$CAP --target-k 1" "NL:--p-raw 1" "LC05:$CAP"; do
    n=${v%%:*}; f=${v#*:}; run=$R/OURS_${n}_s$s
    ds=$IDS; [ $n = LC05 ] && ds=$(cat runs/pro2/train_ids_lc05.txt)
    add train_OURS_${n}_s$s "$SMOKES" "$(trained $run)" "$SO --seed $s --iters $IT $f --outdir $run --datasets $ds"; score $run OURS_${n}_s$s slab
  done
  run=$R/OURS_UNI_s$s; add train_OURS_UNI_s$s "$SMOKES" "$(trained $run)" "$PY baselines/slab_ours_mdist.py train --m-dist uniform --mode subm --slab 2 --aug --data-on-cpu --seed $s --iters $IT $CAP --outdir $run --datasets $IDS"; score $run OURS_UNI_s$s slab
  run=$R/PER_s$s;      add train_PER_s$s "$SMOKES" "$(trained $run)" "$PY baselines/slab_ours.py train --mode per --slab 2 --aug --data-on-cpu --seed $s --iters $IT --p-raw 1 --outdir $run --datasets $IDS"; score $run PER_s$s per
  score runs/ladder/T3_L_s$s OURS_FULL_s$s slab
done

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
run_queue phase1

# phase 2: selection -> walks (ours' selected checkpoints, a in {1, 11}) -> secondary outputs
if [ ! -f $R/selection.json ]; then
  $PY prostate/pro3.py select > $R/select.out 2>&1 || { log "STOPPED: select failed (see $R/select.out)"; exit 1; }
  log "selection written"
fi
NAME=(); DEP=(); DONE=(); CMD=()
while read -r s it; do
  for g in val test; do
    for v in "ANC:1" "ODE:0"; do
      n=${v%%:*}; eta=${v#*:}
      [ $n = ODE ] && [ $s != 101 ] && continue
      O=$R/scores/$g/OURS_${n}_s${s}_it$(printf %04d $it)
      add walk_${n}_s${s}_it${it}_$g "" "test -f $O/neff.csv" "$PY prostate/pro2.py walk --run $R/OURS_s$s --iter $it --group $g --out $O --eta $eta"
    done
  done
done < $R/walk_plan.txt
run_queue walks
if [ ! -f $R/secondary/configs.json ]; then
  $PY prostate/pro3.py sec-configs > $R/sec_configs.out 2>&1 && $PY prostate/pro3.py sec-reuse >> $R/sec_configs.out 2>&1 \
    || { log "STOPPED: secondary configs failed"; exit 1; }
  log "secondary configs written; reuse: $(grep -c 'reused' $R/sec_configs.out) reused, $(grep -c 'RECOMPUTE' $R/sec_configs.out) to recompute"
fi
NAME=(); DEP=(); DONE=(); CMD=()
for m in OURS CDL_SHUF PER OURS_UNI OURS_PD OURS_PR OURS_NL OURS_TK1 OURS_FULL; do for a in 1 6; do
  add sec_${m}_a$a "" "test -f $R/secondary/${m}_a$a/DONE" "$PY prostate/pro3.py sec-outputs --method $m --a $a"
done; done
add sec_OURS_a11 "" "test -f $R/secondary/OURS_a11/DONE" "$PY prostate/pro3.py sec-outputs --method OURS --a 11"
add sec_OURS_ANC_a1 "" "test -f $R/secondary/OURS_ANC_a1/DONE" "$PY prostate/pro3.py sec-outputs --method OURS_ANC --a 1"
add sec_OURS_ODE_a1 "" "test -f $R/secondary/OURS_ODE_a1/DONE" "$PY prostate/pro3.py sec-outputs --method OURS_ODE --a 1"
for a in 1 11; do   # DDM2 only if its configuration changed (sec-reuse copies it otherwise)
  add sec_DDM2F_a$a "" "test -f $R/secondary/DDM2F_a$a/DONE" "$PY prostate/pro3.py sec-outputs --method DDM2F --a $a"
done
run_queue secondary
[ -f $R/secondary/BM4D_a1/DONE ] && [ -f $R/secondary/BM4D_a6/DONE ] || log "NOTE: BM4D secondary outputs need recomputing (CPU, nights)"
log "ALL_DONE"
