#!/usr/bin/env bash
# q17: (1) accuracy of the cheap/heavy/confidence-hybrid predictors from the saved seed weights (Table 5.1 / 5.4);
# (2) DeepLOB with the authors' TF-notebook recipe under our protocol at k=20 and k=50, seeds 0-2 (same flags as
# scripts/deeplob_tf_nb.sh at k=10). One GPU job at a time. Progress: release_logs/q17_queue.log.
cd "$(dirname "$0")/.." || exit 1
Q=release_logs/q17_queue.log
B=experiments/exp_B_hybrid_fi2010
step() { local name=$1; shift; echo "[$(date '+%F %T')] START $name" >> $Q
         "$@" > release_logs/q17_$name.out 2>&1; echo "[$(date '+%F %T')] END   $name rc=$?" >> $Q; }
echo "[$(date '+%F %T')] queue begins" >> $Q
step hybrid_acc python $B/hybrid_accuracy.py --horizons 10 20 50 --seeds 0 1 2 3 4
for h in 20 50; do for s in 0 1 2; do
  step deeplob_tfnb_k${h}_s$s python $B/deeplob_check.py --horizon $h --arch tf_nb --seq 100 --lr 1e-4 --eps 1e-7 \
    --bs 128 --class_weight 0 --clip 0 --select loss --patience 20 --max_epochs 200 --minutes 300 --seed $s \
    --tag tfnb_k${h}_s$s
done; done
echo "[$(date '+%F %T')] queue done" >> $Q
