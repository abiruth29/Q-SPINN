#!/usr/bin/env bash
# DeepLOB as the authors' TF version2 notebook builds and trains it: zero-padded convs (100 LSTM steps), no BatchNorm,
# always-on channel dropout 0.2 before the LSTM; Adam lr 1e-4 (Keras default betas/eps), batch 128, unweighted CE,
# no clipping, best-val-loss checkpoint. Deviations: patience 20 on val loss (the notebook runs 200 epochs with no
# early stop), z-score data (notebook: DecPre), day 7 as validation (notebook: last 20% of days 1-7), horizon k=10.
# Seeds 0-2, one GPU job at a time. Progress: release_logs/q15_queue.log.
cd "$(dirname "$0")/.." || exit 1
Q=release_logs/q15_queue.log
B=experiments/exp_B_hybrid_fi2010
step() { local name=$1; shift; echo "[$(date '+%F %T')] START $name" >> $Q
         "$@" > release_logs/q15_$name.out 2>&1; echo "[$(date '+%F %T')] END   $name rc=$?" >> $Q; }
echo "[$(date '+%F %T')] queue begins" >> $Q
for s in 0 1 2; do
  step deeplob_tfnb_s$s python $B/deeplob_check.py --arch tf_nb --seq 100 --lr 1e-4 --eps 1e-7 --bs 128 \
    --class_weight 0 --clip 0 --select loss --patience 20 --max_epochs 200 --minutes 300 --seed $s --tag tfnb_s$s
done
echo "[$(date '+%F %T')] queue done" >> $Q
