#!/usr/bin/env bash
# PRO1 CPU queue (user 2026-11-19: CPU has priority 18:00-09:00, GPU 09:00-18:00). BM4D, 8 single-threaded workers.
# New slices only inside the window and only if one fits before 09:00 (--fit), never while a GPU job runs
# (runs/pro1/gpu.busy); runs/pro1/cpu.busy exists while slices run (the GPU queue waits on it).
# 1) finish BM4D test, pre-registered grid (32/36 done);  2) amendment: p 2 and 3 on the same central slices,
#    validation then test (p 1.5 was the best of the grid at every a on validation). Resumable per slice.
set -u
export KMP_DUPLICATE_LIB_OK=TRUE CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY="C:/ProgramData/anaconda3/python.exe -u"
R=runs/pro1; Q=$R/queue_cpu.log
W="--window ${CPU_WINDOW:-18:00-09:00} --fit --wait-file $R/gpu.busy --busy-file $R/cpu.busy --workers 8"
step() { local name=$1 out=$2; shift 2
  if ls $out/eval_p*/neff.csv > /dev/null 2>&1; then echo "[$(date +'%m-%d %H:%M:%S')] SKIP $name (done)" >> $Q; return; fi
  echo "[$(date +'%m-%d %H:%M:%S')] START $name" >> $Q
  # exit 0 alone is not proof (a process killed by the encryption client returned 0 on 2026-11-19): require the CSVs
  if $PY prostate/pro1.py classical --method bm4d --central 1 $W --out $out "$@" >> $Q 2>&1 && ls $out/eval_p*/neff.csv > /dev/null 2>&1; then
    echo "[$(date +'%m-%d %H:%M:%S')] DONE $name" >> $Q
  else echo "[$(date +'%m-%d %H:%M:%S')] FAILED $name" >> $Q; exit 1; fi; }
step BM4D_c1_test     $R/BM4D_c1_test     --group test --est-min 85
step BM4D_c1_val_p23  $R/BM4D_c1_val_p23  --group val  --est-min 45 --p 2 3
step BM4D_c1_test_p23 $R/BM4D_c1_test_p23 --group test --est-min 45 --p 2 3
# 3) amendment 4 (2026-11-20): p 4 (a = 1 still preferred the grid maximum p 3 on validation)
step BM4D_c1_val_p4   $R/BM4D_c1_val_p4   --group val  --est-min 30 --p 4
step BM4D_c1_test_p4  $R/BM4D_c1_test_p4  --group test --est-min 30 --p 4
echo "[$(date +'%m-%d %H:%M:%S')] ALL_DONE" >> $Q
