#!/usr/bin/env bash
# Waits for the q13 queue to finish, then runs DeepLOB with the paper's training settings (Zhang et al. 2019,
# Sec. V-A: Adam lr 0.01, epsilon 1, batch 32, early stop after 20 epochs without val-accuracy gain).
# Runs alone: two GPU jobs exhaust the 16 GB laptop's commit limit.
cd "$(dirname "$0")/.." || exit 1
Q=release_logs/q13_queue.log
until grep -q "queue done" $Q; do sleep 60; done
echo "[$(date '+%F %T')] START deeplob_paper_s0" >> $Q
python experiments/exp_B_hybrid_fi2010/deeplob_check.py --seq 100 --lr 0.01 --eps 1 --bs 32 --class_weight 0 \
  --clip 0 --select acc --patience 20 --max_epochs 200 --minutes 600 --seed 0 --tag paper_s0 \
  > release_logs/deeplob_paper_s0.out 2>&1
echo "[$(date '+%F %T')] END   deeplob_paper_s0 rc=$?" >> $Q
