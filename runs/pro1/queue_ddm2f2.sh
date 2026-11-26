#!/bin/bash
# PRO1 Amendments 9-10 / BASE3 Amendments 3-4 (bs with blind-spot radius 4, gate right after stage I): DDM2 as published (nb, scored at full a) and our single-image adaptation
# (bs, scored at a = 1). Seed 101. One GPU job at a time; resumable (stage III resumes from its last checkpoint);
# a step counts as done only if its output exists. Gate: stage-I own-noise share (leak) median <= 0.05 before scoring.
cd "$(dirname "$0")/../.."
export KMP_DUPLICATE_LIB_OK=TRUE PYTHONIOENCODING=utf-8
PY=C:/ProgramData/anaconda3/python.exe
R=runs/pro1; B=runs/base3; Q=$R/queue_ddm2f2.log; L=$R/logs_ddm2f; mkdir -p $L
IDS=$(cat $R/train_ids.txt)
F=baselines/ddm2_faithful.py
log() { echo "[$(date +'%m-%d %H:%M:%S')] $*" >> $Q; }
step() {  # name, done-test, command...
  local name=$1 test=$2; shift 2
  if eval "$test"; then log "SKIP $name (done)"; return 0; fi
  if ls $R/failed_* >/dev/null 2>&1; then log "STOPPED: a failed_* marker exists"; exit 1; fi
  while [ -f $R/cpu.busy ] || [ -f $R/gpu.busy ] || [ -f $R/gpu.hold ]; do sleep 60; done
  touch $R/gpu.busy; log "START $name"; t0=$(date +%s)
  "$@" > $L/$name.txt 2>&1; rc=$?
  rm -f $R/gpu.busy
  if [ $rc -eq 0 ] && eval "$test"; then log "DONE $name in $(( ($(date +%s) - t0) / 60 )) min"
  else log "FAILED $name (rc $rc)"; touch $R/failed_$name; log "STOPPED"; exit 1; fi
}
gate() {  # name, leak json
  if $PY -c "import json,sys; d=json.load(open('$2')); print('$1 leak', d); sys.exit(0 if abs(d['stage I']['median']) <= 0.05 else 1)" >> $Q 2>&1; then
    log "GATE OK $1"
  else log "GATE FAILED $1"; touch $R/failed_gate_$1; log "STOPPED"; exit 1; fi
}
train() {  # tag, variant, outdir, datasets...
  local tag=$1 v=$2 out=$3; shift 3
  step s1_$tag "test -f $out/stage1/ckpt/s1_010000.pkl" $PY $F stage1 --variant $v --outdir $out --datasets "$@"
  step s3_$tag "test -f $out/stage3/ckpt/s3_100000.pkl" $PY $F stage3 --variant $v --outdir $out --datasets "$@"
}
log "queue start"
P_NB=$R/DDM2F_nb_s101; P_BS=$R/DDM2F_bs4_s101; A_NB=$B/DDM2F_nb_s101; A_BS=$B/DDM2F_bs4_s101
bs_train() {  # tag, outdir, a, datasets...  (stage I R = 4 -> stage-I gate -> stage III)
  local tag=$1 out=$2 a=$3; shift 3
  step s1_$tag "test -f $out/stage1/ckpt/s1_010000.pkl" $PY $F stage1 --variant bs --bs-r 4 --outdir $out --datasets "$@"
  step leak1_$tag "test -f $out/leak_a${a}_stage1.json" $PY $F leak --run $out --a $a --stage1-only; gate $tag $out/leak_a${a}_stage1.json
  step s3_$tag "test -f $out/stage3/ckpt/s3_100000.pkl" $PY $F stage3 --variant bs --outdir $out --datasets "$@"
  step leak_$tag "test -f $out/leak_a${a}.json" $PY $F leak --run $out --a $a
}
# prostate, our single-image adaptation (R = 4)
bs_train pro_bs4 $P_BS 1 $IDS
step val_pro_bs4 "test -f $R/scores/val/DDM2F_bs4_s101_a1/neff.csv" $PY $F pro1 --run $P_BS --a 1 --group val --every 3 --out $R/scores/val/DDM2F_bs4_s101_a1
# ASL, DDM2 as published
train asl_nb nb $A_NB 1 5
step leak_asl_nb "test -f $A_NB/leak_a9.json" $PY $F leak --run $A_NB --a 9; gate asl_nb $A_NB/leak_a9.json
step eval_asl_nb "test -f $A_NB/eval_a9/neff.csv" $PY $F asl --run $A_NB --a 9 --datasets 6 8 --out $A_NB/eval_a9
# ASL, our single-image adaptation (R = 4)
bs_train asl_bs4 $A_BS 1 1 5
step eval_asl_bs4 "test -f $A_BS/eval_a1/neff.csv" $PY $F asl --run $A_BS --a 1 --datasets 6 8 --out $A_BS/eval_a1
# prostate test (every r scored; dial r from validation in the report)
step test_pro_nb "test -f $R/scores/test/DDM2F_nb_s101_a11/neff.csv" $PY $F pro1 --run $P_NB --a 11 --group test --out $R/scores/test/DDM2F_nb_s101_a11
step test_pro_bs4 "test -f $R/scores/test/DDM2F_bs4_s101_a1/neff.csv" $PY $F pro1 --run $P_BS --a 1 --group test --out $R/scores/test/DDM2F_bs4_s101_a1
log "ALL_DONE"
