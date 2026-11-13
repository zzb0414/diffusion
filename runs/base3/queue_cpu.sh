#!/usr/bin/env bash
# BASE3 phase A (Archive/BASE3/PREREGISTRATION.md): BM3D then BM4D on the CPU. Resumable. Progress in runs/base3/queue_cpu.log.
set -u
PY="C:/ProgramData/anaconda3/python.exe -X utf8 -u"
Q=runs/base3/queue_cpu.log
for m in bm3d bm4d; do
  M=$(echo $m | tr a-z A-Z)
  [ -f runs/base3/$M/eval_p1.5/neff.csv ] && continue
  rm -rf runs/base3/$M
  echo "[$(date +%H:%M:%S)] START $m" >> $Q
  CUDA_VISIBLE_DEVICES=-1 $PY baselines/base3.py classical --method $m --datasets 6 8 --workers 12 --out runs/base3/$M > runs/base3/logs/$m.txt 2>&1 || { echo "[$(date +%H:%M:%S)] FAILED $m" >> $Q; exit 1; }
done
echo "[$(date +%H:%M:%S)] ALL_DONE" >> $Q; touch runs/base3/queue_cpu.done
