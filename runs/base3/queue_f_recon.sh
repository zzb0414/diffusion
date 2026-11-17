#!/usr/bin/env bash
# Offline recon of the 2026-11-16 ASL scans (subjects C and D, coil1 + coil2), appended after queue_e.
# Waits until queue_e has ended (ALL_DONE or FAILED in its log), then reconstructs one scan at a time on the GPU
# (spiral/prepare_asl_dataset.py, omega GIRF; raw parts joined into local temp first, as in asl_for_diffusion/README).
# Outputs stay in local temp until checked; resumable (a finished scan is skipped). Log: runs/base3/queue_f.log
# Scan list: runs/base3/queue_f_scans.txt (local only, not in git: it holds scanner series ids).
set -u
PY="C:/ProgramData/anaconda3/python.exe -X utf8 -u"
Q=runs/base3/queue_f.log; QE=runs/base3/queue_e.log
T="$TEMP/asl_1116"
SH="${ASL_RAW_SHARE:?set ASL_RAW_SHARE to the raw-data share root}/20261116"   # share path kept out of git
PREP="../spiral/prepare_asl_dataset.py"
until grep -qE "ALL_DONE|FAILED" $QE; do sleep 60; done
echo "[$(date +%H:%M:%S)] queue_e ended: $(grep -E 'ALL_DONE|FAILED' $QE | tail -1)" >> $Q
fail=0
while read -r tag folder; do
  [ -z "$tag" ] && continue
  out=$T/$tag/scan.npy
  if [ -f $T/$tag/scan_label.npy ]; then echo "[$(date +%H:%M:%S)] skip $tag (done)" >> $Q; continue; fi
  echo "[$(date +%H:%M:%S)] START recon $tag" >> $Q
  mkdir -p $T/$tag
  if (cd ../spiral && $PY prepare_asl_dataset.py "$SH/$folder" --out "$out" --scanner omega --workdir "$T/work" --overwrite) > $T/$tag/recon.log 2>&1 \
     && [ -f $T/$tag/scan_label.npy ]; then
    echo "[$(date +%H:%M:%S)] DONE recon $tag" >> $Q
  else
    echo "[$(date +%H:%M:%S)] FAILED recon $tag (see $T/$tag/recon.log)" >> $Q; fail=1
  fi
done < runs/base3/queue_f_scans.txt
[ $fail = 0 ] && echo "[$(date +%H:%M:%S)] ALL_DONE" >> $Q || echo "[$(date +%H:%M:%S)] ENDED WITH FAILURES" >> $Q
