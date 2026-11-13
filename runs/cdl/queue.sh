#!/usr/bin/env bash
# CDL2x2 (Archive/CDL2x2/PREREGISTRATION.md). Starts after AUGFAIR. One GPU job at a time. Resumable.
# Progress lines go to runs/cdl/queue.log.
set -u
PY="C:/ProgramData/anaconda3/python.exe -X utf8 -u"
R=runs/cdl; Q=$R/queue.log; mkdir -p $R/logs
until [ -f runs/augfair/queue.done ] || grep -qs FAILED runs/augfair/queue.log; do sleep 60; done
grep -qs FAILED runs/augfair/queue.log && { echo "[$(date +%H:%M:%S)] FAILED: AUGFAIR failed, not starting" >> $Q; exit 1; }
run() { local t=$1; shift; echo "[$(date +%H:%M:%S)] START $t" >> $Q; "$@" || { echo "[$(date +%H:%M:%S)] FAILED $t" >> $Q; exit 1; }; }
run "report dry" $PY baselines/cdl_report.py --dry >> $Q 2>&1
run "verify" $PY baselines/cdlnet.py verify >> $Q 2>&1
for s in 101 102; do for spec in "CDL_SHUF shuf" "CDL_SUBM subm"; do
  set -- $spec; arm=$1; d=$R/${arm}_s$s
  grep -qs DONE $d/foldall/train.log || { rm -rf $d/foldall; run "train $arm s$s" $PY baselines/cdlnet.py train --train $2 --seed $s --outdir $d > $R/logs/train_${arm}_s$s.txt 2>&1; }
  for it in 1000 2000 3000; do
    [ -f $d/eval_it$it/neff.csv ] || { rm -rf $d/eval_it$it; run "eval $arm s$s it$it" $PY baselines/cdlnet.py eval --run $d --iter $it --datasets 6 8 --out $d/eval_it$it > $R/logs/eval_${arm}_s${s}_it$it.txt 2>&1; }
  done
done; done
run "report" $PY baselines/cdl_report.py > $R/logs/report.txt 2>&1
echo "[$(date +%H:%M:%S)] ALL_DONE" >> $Q; touch $R/queue.done
