#!/usr/bin/env bash
# BASE3 + NMAP, final order (replaces queue_c / queue_d, stopped 2026-11-16 at the user's request: GPU work first, no
# CPU/GPU overlap, checkpoints for long tasks). Order:
#   1. GPU: rescoring on the split subset (skips done), NMAP arms (train + eval), NMAP report
#   2. GPU: DDM2 on the current protocol (stage I, stage III, eval)
#   3. CPU alone: BM4D (single-threaded workers; per-slice checkpoints in runs/base3/BM4D/parts, resumes)
#   4. BASE3 report
# One job at a time. Resumable at every step. Progress lines go to runs/base3/queue_e.log.
set -u
PY="C:/ProgramData/anaconda3/python.exe -X utf8 -u"
R=runs/base3; Q=$R/queue_e.log; mkdir -p $R/logs runs/nmap/logs runs/ddm2cur
run() { local t=$1; shift; echo "[$(date +%H:%M:%S)] START $t" >> $Q; "$@" || { echo "[$(date +%H:%M:%S)] FAILED $t" >> $Q; exit 1; }; }
need() { [ -f "$1" ] || { echo "[$(date +%H:%M:%S)] FAILED: expected output missing: $1" >> $Q; exit 1; }; }
for spec in "AUG slab runs/lever/AUG" "SUBM3D slab runs/slab/SUBM3D" "SHUF3D r2r runs/r2r/SHUF3D" "SHUF3D_AUG r2r runs/augfair/SHUF3D_AUG" "CDL_SHUF cdl runs/cdl/CDL_SHUF"; do
  set -- $spec; arm=$1; kind=$2; src=$3
  for s in 101 102; do for it in 1000 2000 3000; do
    d=$R/${arm}_s$s/eval_it$it
    [ -f $d/neff.csv ] || { rm -rf $d; run "rescore $arm s$s it$it" $PY baselines/base3.py model --run ${src}_s$s --kind $kind --iter $it --datasets 6 8 --out $d > $R/logs/rescore_${arm}_s${s}_it$it.txt 2>&1; need $d/neff.csv; }
  done; done
done
for arm in NMAP_OURS NMAP_UNET NMAP_CDL; do for s in 101 102; do
  m=runs/nmap/${arm}_s$s
  grep -qs DONE $m/foldall/train.log || { rm -rf $m/foldall; run "train $arm s$s" $PY baselines/nmap.py train --arm $arm --seed $s --outdir $m > runs/nmap/logs/train_${arm}_s$s.txt 2>&1; need $m/foldall/ckpt/mse_003000.pkl; }
  for it in 1000 2000 3000; do
    d=$R/${arm}_s$s/eval_it$it
    [ -f $d/neff.csv ] || { rm -rf $d; run "eval $arm s$s it$it" $PY baselines/nmap.py eval --run $m --iter $it --datasets 6 8 --out $d > runs/nmap/logs/eval_${arm}_s${s}_it$it.txt 2>&1; need $d/neff.csv; }
  done
done; done
[ -f runs/nmap/report/summary.json ] || { run "nmap report dry" $PY baselines/nmap_report.py --dry >> $Q 2>&1; run "nmap report" $PY baselines/nmap_report.py > runs/nmap/logs/report.txt 2>&1; need runs/nmap/report/summary.json; }
for s in 101 102; do
  m=runs/ddm2cur/s$s
  grep -qs "DONE stage1" $m/stage1/train.log || { rm -rf $m/stage1; run "ddm2 stage1 s$s" $PY baselines/ddm2_cur.py stage1 --seed $s --outdir $m > $R/logs/ddm2_stage1_s$s.txt 2>&1; }
  grep -qs "DONE stage3" $m/stage3/train.log || { rm -rf $m/stage3; run "ddm2 stage3 s$s" $PY baselines/ddm2_cur.py stage3 --seed $s --outdir $m > $R/logs/ddm2_stage3_s$s.txt 2>&1; }
  for it in 1000 2000 3000; do
    d=$R/DDM2_s$s/eval_it$it
    [ -f $d/neff.csv ] || { rm -rf $d; run "ddm2 eval s$s it$it" $PY baselines/ddm2_cur.py eval --run $m --iter $it --datasets 6 8 --out $d > $R/logs/ddm2_eval_s${s}_it$it.txt 2>&1; need $d/neff.csv; }
  done
done
if [ ! -f $R/BM4D/eval_p1.5/neff.csv ]; then
  rm -rf $R/BM4D/eval_p*                     # keep $R/BM4D/parts (per-slice checkpoints)
  run "bm4d (CPU alone)" env CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $PY baselines/base3.py classical --method bm4d --datasets 6 8 --workers 15 --out $R/BM4D > $R/logs/bm4d_$(date +%m%d_%H%M).txt 2>&1
  need $R/BM4D/eval_p1.5/neff.csv
fi
run "base3 report dry" $PY baselines/base3_report.py --dry >> $Q 2>&1
run "base3 report" $PY baselines/base3_report.py > $R/logs/report.txt 2>&1
echo "[$(date +%H:%M:%S)] ALL_DONE" >> $Q; touch $R/queue_e.done
