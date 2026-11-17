#!/usr/bin/env bash
# BM4D rerun after the thread fix (2026-11-17: bm4d's default num_threads = 0 thrashed with several workers; base3.py
# now passes num_threads = 1). The 4 light-test slices (0-3, same code) are reused as checkpoints; the other 64 run
# with 8 single-threaded workers (one per physical core). Then the BASE3 report. Log: runs/base3/queue_g.log
set -u
PY="C:/ProgramData/anaconda3/python.exe -X utf8 -u"
R=runs/base3; Q=$R/queue_g.log
run() { local t=$1; shift; echo "[$(date +%H:%M:%S)] START $t" >> $Q; "$@" || { echo "[$(date +%H:%M:%S)] FAILED $t" >> $Q; exit 1; }; }
need() { [ -f "$1" ] || { echo "[$(date +%H:%M:%S)] FAILED: expected output missing: $1" >> $Q; exit 1; }; }
mkdir -p $R/BM4D/parts
for f in "$TEMP"/bm4d_light/parts/slice_00[0-3].json; do [ -f $R/BM4D/parts/$(basename $f) ] || cp "$f" $R/BM4D/parts/; done
echo "[$(date +%H:%M:%S)] reused $(ls $R/BM4D/parts | grep -c json) light-test slices" >> $Q
if [ ! -f $R/BM4D/eval_p1.5/neff.csv ]; then
  rm -rf $R/BM4D/eval_p*
  run "bm4d (CPU alone, 8 workers)" env CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $PY baselines/base3.py classical --method bm4d --datasets 6 8 --workers 8 --out $R/BM4D > $R/logs/bm4d_$(date +%m%d_%H%M).txt 2>&1
  need $R/BM4D/eval_p1.5/neff.csv
fi
run "base3 report dry" $PY baselines/base3_report.py --dry >> $Q 2>&1
run "base3 report" $PY baselines/base3_report.py > $R/logs/report.txt 2>&1
echo "[$(date +%H:%M:%S)] ALL_DONE" >> $Q; touch $R/queue_g.done
