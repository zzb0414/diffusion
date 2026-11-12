#!/usr/bin/env bash
# LEVER (Archive/LEVER/PREREGISTRATION.md). One GPU job at a time. Resumable. Progress lines go to runs/lever/queue.log.
set -u
PY="C:/ProgramData/anaconda3/python.exe -X utf8 -u"
R=runs/lever; Q=$R/queue.log; mkdir -p $R/logs
run() { local t=$1; shift; echo "[$(date +%H:%M:%S)] START $t" >> $Q; "$@" || { echo "[$(date +%H:%M:%S)] FAILED $t" >> $Q; exit 1; }; }
for s in 101 102; do for spec in "P10|--p-raw 1.0" "P08|--p-raw 0.8" "PW|--m-weight precision" "AUG|--aug"; do
  arm=${spec%%|*}; opt=${spec#*|}; d=$R/${arm}_s$s
  grep -qs DONE $d/foldall/train.log || { rm -rf $d/foldall; run "train $arm s$s" $PY baselines/slab_ours.py train --mode subm --slab 2 $opt --seed $s --outdir $d > $R/logs/train_${arm}_s$s.txt 2>&1; }
  for it in 1000 2000 3000; do
    [ -f $d/eval_it$it/neff.csv ] || { rm -rf $d/eval_it$it; run "eval $arm s$s it$it" $PY baselines/slab_ours.py eval --run $d --iter $it --datasets 6 8 --out $d/eval_it$it > $R/logs/eval_${arm}_s${s}_it$it.txt 2>&1; }
  done
done; done
run "report dry" $PY baselines/lever_report.py --dry >> $Q 2>&1
run "report" $PY baselines/lever_report.py > $R/logs/report.txt 2>&1
echo "[$(date +%H:%M:%S)] ALL_DONE" >> $Q; touch $R/queue.done
