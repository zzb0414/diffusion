#!/usr/bin/env bash
# R2R (Archive/R2R/PREREGISTRATION.md). One GPU job at a time. Resumable. Progress lines go to runs/r2r/queue.log.
set -u
PY="C:/ProgramData/anaconda3/python.exe -X utf8 -u"
R=runs/r2r; Q=$R/queue.log; mkdir -p $R/logs
run() { local t=$1; shift; echo "[$(date +%H:%M:%S)] START $t" >> $Q; "$@" || { echo "[$(date +%H:%M:%S)] FAILED $t" >> $Q; exit 1; }; }
for s in 101 102; do for spec in "FIX fix 0" "SHUF shuf 0" "SHUFG shufg 0" "SHUF3D shuf 2"; do
  set -- $spec; arm=$1; d=$R/${arm}_s$s
  grep -qs DONE $d/foldall/train.log || { rm -rf $d/foldall; run "train $arm s$s" $PY baselines/rep2rep.py train --pairing $2 --slab $3 --seed $s --outdir $d > $R/logs/train_${arm}_s$s.txt 2>&1; }
  for it in 1000 2000 3000; do
    [ -f $d/eval_it$it/neff.csv ] || { rm -rf $d/eval_it$it; run "eval $arm s$s it$it" $PY baselines/rep2rep.py eval --run $d --iter $it --datasets 6 8 --out $d/eval_it$it > $R/logs/eval_${arm}_s${s}_it$it.txt 2>&1; }
  done
done; done
for s in 101 102; do for spec in "PER per runs/subj/PER_s$s" "SUB sub runs/subj/SUB_s$s" "SUBM sub runs/coil/subj/SUBM_s$s"; do
  set -- $spec; arm=$1; d=$R/ours/${arm}_s$s
  for it in 1000 2000 3000; do
    [ -f $d/eval_it$it/neff.csv ] || { rm -rf $d/eval_it$it; run "eval ours $arm s$s it$it (1110)" $PY experiments/_gr_eval.py --run $3 --iter $it --mode $2 --datasets 8 --single --out $d/eval_it$it > $R/logs/eval_ours_${arm}_s${s}_it$it.txt 2>&1; }
  done
done; done
run "report dry" $PY baselines/r2r_report.py --dry >> $Q 2>&1
run "report" $PY baselines/r2r_report.py > $R/logs/report.txt 2>&1
echo "[$(date +%H:%M:%S)] ALL_DONE" >> $Q; touch $R/queue.done
