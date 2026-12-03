#!/usr/bin/env bash
# Waits for the q15 queue (TF-notebook recipe under our protocol) to finish, then runs the exact TF-notebook protocol
# port, seed 0, 200 epochs. One GPU job at a time. Progress: release_logs/q16_queue.log.
cd "$(dirname "$0")/.." || exit 1
Q=release_logs/q16_queue.log
echo "[$(date '+%F %T')] waiting for q15" >> $Q
until grep -q "queue done" release_logs/q15_queue.log; do sleep 60; done
while pgrep -f deeplob_check.py >/dev/null 2>&1 || tasklist 2>/dev/null | grep -qi "^python.exe"; do sleep 60; done
echo "[$(date '+%F %T')] START deeplob_exact_tfnb_s0" >> $Q
python experiments/exp_B_hybrid_fi2010/deeplob_exact_tf_nb.py --seed 0 > release_logs/q16_deeplob_exact_tfnb_s0.out 2>&1
echo "[$(date '+%F %T')] END   deeplob_exact_tfnb_s0 rc=$?" >> $Q
