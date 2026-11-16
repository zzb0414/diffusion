#!/usr/bin/env bash
# BASE3 phase B, DDM2 on the current protocol (baselines/ddm2_cur.py), then the BASE3 report. Starts after queue_c
# (rescoring, NMAP, BM4D) so the CPU is free; aborts if queue_c failed. One GPU job at a time. Resumable.
# Progress lines go to runs/base3/queue_d.log.
set -u
PY="C:/ProgramData/anaconda3/python.exe -X utf8 -u"
R=runs/base3; Q=$R/queue_d.log; mkdir -p $R/logs runs/ddm2cur
until [ -f $R/queue_c.done ] || grep -qs FAILED $R/queue_c.log; do sleep 60; done
grep -qs FAILED $R/queue_c.log && { echo "[$(date +%H:%M:%S)] FAILED: queue_c failed, not starting" >> $Q; exit 1; }
run() { local t=$1; shift; echo "[$(date +%H:%M:%S)] START $t" >> $Q; "$@" || { echo "[$(date +%H:%M:%S)] FAILED $t" >> $Q; exit 1; }; }
for s in 101 102; do
  m=runs/ddm2cur/s$s
  grep -qs "DONE stage1" $m/stage1/train.log || { rm -rf $m/stage1; run "ddm2 stage1 s$s" $PY baselines/ddm2_cur.py stage1 --seed $s --outdir $m > $R/logs/ddm2_stage1_s$s.txt 2>&1; }
  grep -qs "DONE stage3" $m/stage3/train.log || { rm -rf $m/stage3; run "ddm2 stage3 s$s" $PY baselines/ddm2_cur.py stage3 --seed $s --outdir $m > $R/logs/ddm2_stage3_s$s.txt 2>&1; }
  for it in 1000 2000 3000; do
    d=$R/DDM2_s$s/eval_it$it
    [ -f $d/neff.csv ] || { rm -rf $d; run "ddm2 eval s$s it$it" $PY baselines/ddm2_cur.py eval --run $m --iter $it --datasets 6 8 --out $d > $R/logs/ddm2_eval_s${s}_it$it.txt 2>&1; }
  done
done
run "base3 report dry" $PY baselines/base3_report.py --dry >> $Q 2>&1
run "base3 report" $PY baselines/base3_report.py > $R/logs/report.txt 2>&1
echo "[$(date +%H:%M:%S)] ALL_DONE" >> $Q; touch $R/queue_d.done
