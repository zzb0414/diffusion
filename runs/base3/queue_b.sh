#!/usr/bin/env bash
# BASE3 phase B, part 1 (Archive/BASE3/PREREGISTRATION.md): rescore the existing learned models on the split subset
# (GPU, one job at a time), then rerun BM4D on the CPU (the 2026-11-13 BM4D run ended without output at 07:47:58,
# together with a CDL eval). BM4D runs alone, single-threaded workers: on 2026-11-13 it starved the GPU queue's CPU
# work (training 25x slower). Resumable. Progress lines go to runs/base3/queue_b.log.
set -u
PY="C:/ProgramData/anaconda3/python.exe -X utf8 -u"
R=runs/base3; Q=$R/queue_b.log; mkdir -p $R/logs
run() { local t=$1; shift; echo "[$(date +%H:%M:%S)] START $t" >> $Q; "$@" || { echo "[$(date +%H:%M:%S)] FAILED $t" >> $Q; exit 1; }; }
for spec in "AUG slab runs/lever/AUG" "SUBM3D slab runs/slab/SUBM3D" "SHUF3D_AUG r2r runs/augfair/SHUF3D_AUG" "CDL_SHUF cdl runs/cdl/CDL_SHUF"; do
  set -- $spec; arm=$1; kind=$2; src=$3
  for s in 101 102; do for it in 1000 2000 3000; do
    d=$R/${arm}_s$s/eval_it$it
    [ -f $d/neff.csv ] || { rm -rf $d; run "rescore $arm s$s it$it" $PY baselines/base3.py model --run ${src}_s$s --kind $kind --iter $it --datasets 6 8 --out $d > $R/logs/rescore_${arm}_s${s}_it$it.txt 2>&1; }
  done; done
done
if [ ! -f $R/BM4D/eval_p1.5/neff.csv ]; then
  rm -rf $R/BM4D
  run "bm4d" env CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $PY baselines/base3.py classical --method bm4d --datasets 6 8 --workers 15 --out $R/BM4D > $R/logs/bm4d.txt 2>&1
  [ -f $R/BM4D/eval_p1.5/neff.csv ] || { echo "[$(date +%H:%M:%S)] FAILED bm4d: no output" >> $Q; exit 1; }
fi
echo "[$(date +%H:%M:%S)] ALL_DONE" >> $Q; touch $R/queue_b.done
