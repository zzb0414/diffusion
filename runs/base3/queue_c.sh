#!/usr/bin/env bash
# BASE3 phase B + NMAP (Archive/BASE3, Archive/NMAP): replaces queue_b.sh (stopped 2026-11-16 after the AUG rescoring,
# to put the GPU work before BM4D). Order: rescore the learned scalar models on the split subset; train + score the
# NMAP arms; NMAP report; then BM4D alone on the CPU (single-threaded workers). One GPU job at a time. Resumable.
# Progress lines go to runs/base3/queue_c.log.
set -u
PY="C:/ProgramData/anaconda3/python.exe -X utf8 -u"
R=runs/base3; Q=$R/queue_c.log; mkdir -p $R/logs runs/nmap/logs
run() { local t=$1; shift; echo "[$(date +%H:%M:%S)] START $t" >> $Q; "$@" || { echo "[$(date +%H:%M:%S)] FAILED $t" >> $Q; exit 1; }; }
for spec in "AUG slab runs/lever/AUG" "SUBM3D slab runs/slab/SUBM3D" "SHUF3D r2r runs/r2r/SHUF3D" "SHUF3D_AUG r2r runs/augfair/SHUF3D_AUG" "CDL_SHUF cdl runs/cdl/CDL_SHUF"; do
  set -- $spec; arm=$1; kind=$2; src=$3
  for s in 101 102; do for it in 1000 2000 3000; do
    d=$R/${arm}_s$s/eval_it$it
    [ -f $d/neff.csv ] || { rm -rf $d; run "rescore $arm s$s it$it" $PY baselines/base3.py model --run ${src}_s$s --kind $kind --iter $it --datasets 6 8 --out $d > $R/logs/rescore_${arm}_s${s}_it$it.txt 2>&1; }
  done; done
done
run "nmap verify" $PY baselines/nmap.py verify >> $Q 2>&1
for arm in NMAP_OURS NMAP_UNET NMAP_CDL; do for s in 101 102; do
  m=runs/nmap/${arm}_s$s
  grep -qs DONE $m/foldall/train.log || { rm -rf $m/foldall; run "train $arm s$s" $PY baselines/nmap.py train --arm $arm --seed $s --outdir $m > runs/nmap/logs/train_${arm}_s$s.txt 2>&1; }
  for it in 1000 2000 3000; do
    d=$R/${arm}_s$s/eval_it$it
    [ -f $d/neff.csv ] || { rm -rf $d; run "eval $arm s$s it$it" $PY baselines/nmap.py eval --run $m --iter $it --datasets 6 8 --out $d > runs/nmap/logs/eval_${arm}_s${s}_it$it.txt 2>&1; }
  done
done; done
run "nmap report dry" $PY baselines/nmap_report.py --dry >> $Q 2>&1
run "nmap report" $PY baselines/nmap_report.py > runs/nmap/logs/report.txt 2>&1
if [ ! -f $R/BM4D/eval_p1.5/neff.csv ]; then
  rm -rf $R/BM4D
  run "bm4d" env CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $PY baselines/base3.py classical --method bm4d --datasets 6 8 --workers 15 --out $R/BM4D > $R/logs/bm4d.txt 2>&1
  [ -f $R/BM4D/eval_p1.5/neff.csv ] || { echo "[$(date +%H:%M:%S)] FAILED bm4d: no output" >> $Q; exit 1; }
fi
echo "[$(date +%H:%M:%S)] ALL_DONE" >> $Q; touch $R/queue_c.done
