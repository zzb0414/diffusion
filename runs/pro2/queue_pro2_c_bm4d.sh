#!/usr/bin/env bash
# PRO2 queue C (CPU, nights 20:00-07:00 only, after queue B's GPU part): BM4D secondary outputs (central slice of every
# scan, its fold's selected p and r), a = 1 then 6, 8 single-threaded shards. A shard starts no new scan after 07:00;
# unfinished scans resume the next night. Log: queue_pro2_c.log.
set -u
export KMP_DUPLICATE_LIB_OK=TRUE PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY="C:/ProgramData/anaconda3/python.exe -u"
R=runs/pro2; Q=$R/queue_pro2_c.log; S=$R/secondary
log() { echo "[$(date +'%m-%d %H:%M:%S')] $*" >> $Q; }
night() { local h=$((10#$(date +%H))); [ $h -ge 20 ] || [ $h -lt 7 ]; }
until grep -qE "ALL_DONE|STOPPED" $R/queue_pro2_b.log 2>/dev/null; do sleep 300; done
grep -q ALL_DONE $R/queue_pro2_b.log || { log "queue B stopped: not starting"; exit 1; }
log "queue C start"
for a in 1 6; do
  while [ ! -f $S/BM4D_a$a/DONE ]; do
    until night && [ ! -f $R/gpu.busy ]; do sleep 300; done
    touch $R/cpu.busy; log "START BM4D a=$a (8 shards)"
    for i in 0 1 2 3 4 5 6 7; do
      $PY prostate/pro2_secondary.py outputs --method BM4D --a $a --cpu --shard $i --shards 8 --until 07:00-20:00 > $R/bm4d_sec_a${a}_shard$i.out 2>&1 &
    done
    wait; rm -f $R/cpu.busy
    if [ -f $S/BM4D_a$a/DONE ]; then log "DONE BM4D a=$a"; else log "BM4D a=$a paused (window end or failure; see $R/bm4d_sec_a${a}_shard*.out)"; sleep 600; fi
    grep -l "Traceback" $R/bm4d_sec_a${a}_shard*.out >/dev/null 2>&1 && { log "FAILED BM4D a=$a (traceback)"; exit 1; }
  done
done
log "ALL_DONE"
