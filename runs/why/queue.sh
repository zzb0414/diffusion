#!/usr/bin/env bash
# WHY (Archive/WHY/PREREGISTRATION.md). Waits for the LEVER queue; one GPU job at a time. Resumable.
set -u
PY="C:/ProgramData/anaconda3/python.exe -X utf8 -u"
R=runs/why; Q=$R/queue.log; mkdir -p $R/logs
until [ -f runs/lever/queue.done ]; do
  grep -qs FAILED runs/lever/queue.log && { echo "[$(date +%H:%M:%S)] LEVER FAILED; WHY not started" >> $Q; exit 1; }
  sleep 60
done
run() { local t=$1; shift; echo "[$(date +%H:%M:%S)] START $t" >> $Q; "$@" || { echo "[$(date +%H:%M:%S)] FAILED $t" >> $Q; exit 1; }; }
for s in 101 102; do for spec in "SHUFU|--pairing shufu" "SHUF_F50|--pairing shuf --frac 0.5" "SHUF_F25|--pairing shuf --frac 0.25"; do
  arm=${spec%%|*}; opt=${spec#*|}; d=$R/${arm}_s$s
  grep -qs DONE $d/foldall/train.log || { rm -rf $d/foldall; run "train $arm s$s" $PY baselines/rep2rep_why.py train $opt --seed $s --outdir $d > $R/logs/train_${arm}_s$s.txt 2>&1; }
  for it in 1000 2000 3000; do
    [ -f $d/eval_it$it/neff.csv ] || { rm -rf $d/eval_it$it; run "eval $arm s$s it$it" $PY baselines/rep2rep_why.py eval --run $d --iter $it --datasets 6 8 --out $d/eval_it$it > $R/logs/eval_${arm}_s${s}_it$it.txt 2>&1; }
  done
done; done
run "report dry" $PY baselines/why_report.py --dry >> $Q 2>&1
run "report" $PY baselines/why_report.py > $R/logs/report.txt 2>&1
echo "[$(date +%H:%M:%S)] ALL_DONE" >> $Q; touch $R/queue.done
