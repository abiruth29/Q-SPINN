#!/usr/bin/env bash
# DeepLOB as the paper's text describes it (zero-padded convs -> 100 LSTM steps, no BatchNorm) with the paper's
# training settings, seeds 0-2, one GPU job at a time. Progress: release_logs/q14_queue.log.
cd "$(dirname "$0")/.." || exit 1
Q=release_logs/q14_queue.log
B=experiments/exp_B_hybrid_fi2010
step() { local name=$1; shift; echo "[$(date '+%F %T')] START $name" >> $Q
         "$@" > release_logs/q14_$name.out 2>&1; echo "[$(date '+%F %T')] END   $name rc=$?" >> $Q; }
echo "[$(date '+%F %T')] queue begins" >> $Q
for s in 0 1 2; do
  step deeplob_paperarch_s$s python $B/deeplob_check.py --arch paper --seq 100 --lr 0.01 --eps 1 --bs 32 \
    --class_weight 0 --clip 0 --select acc --patience 20 --max_epochs 200 --minutes 600 --seed $s --tag paperarch_s$s
done
echo "[$(date '+%F %T')] queue done" >> $Q
