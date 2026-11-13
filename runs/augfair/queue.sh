#!/usr/bin/env bash
# AUGFAIR (Archive/AUGFAIR/PREREGISTRATION.md). One GPU job at a time. Resumable. Progress lines go to runs/augfair/queue.log.
set -u
PY="C:/ProgramData/anaconda3/python.exe -X utf8 -u"
R=runs/augfair; Q=$R/queue.log; mkdir -p $R/logs
run() { local t=$1; shift; echo "[$(date +%H:%M:%S)] START $t" >> $Q; "$@" || { echo "[$(date +%H:%M:%S)] FAILED $t" >> $Q; exit 1; }; }
run "report dry" $PY baselines/augfair_report.py --dry >> $Q 2>&1
for s in 101 102; do
  d=$R/SHUF3D_AUG_s$s
  grep -qs DONE $d/foldall/train.log || { rm -rf $d/foldall; run "train SHUF3D_AUG s$s" $PY baselines/rep2rep.py train --pairing shuf --slab 2 --aug --seed $s --outdir $d > $R/logs/train_s$s.txt 2>&1; }
  for it in 1000 2000 3000; do
    [ -f $d/eval_it$it/neff.csv ] || { rm -rf $d/eval_it$it; run "eval SHUF3D_AUG s$s it$it" $PY baselines/rep2rep.py eval --run $d --iter $it --datasets 6 8 --out $d/eval_it$it > $R/logs/eval_s${s}_it$it.txt 2>&1; }
  done
done
run "report" $PY baselines/augfair_report.py > $R/logs/report.txt 2>&1
echo "[$(date +%H:%M:%S)] ALL_DONE" >> $Q; touch $R/queue.done
