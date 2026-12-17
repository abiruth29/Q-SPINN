#!/usr/bin/env bash
# q21: after the q20 pilot has been reviewed: seeds 1-4 on the future-only labels, summaries, hybrid accuracy, then
# DeepLOB with the authors' TF-notebook recipe (3 seeds per horizon). Finished steps are skipped.
cd "$(dirname "$0")/.." || exit 1
SEEDS="0 1 2 3 4" bash scripts/q20_future_labels_pilot.sh
Q=release_logs/q21_queue.log; B=experiments/exp_B_hybrid_fi2010; D=$B/futurelabels_f40
export QSPINN_N_FEATURES=40 QSPINN_SETUP2_PATH=data/reference/fi2010/fi2010_setup2_future_labels.parquet
step() { local name=$1 done=$2; shift 2; [ -e "$done" ] && return
         echo "[$(date '+%F %T')] START $name" >> $Q; "$@" > release_logs/q21_$name.out 2>&1; local rc=$?
         echo "[$(date '+%F %T')] END   $name rc=$rc" >> $Q; }
for h in 10 20 50; do python $B/aggregate_seeds.py --horizon $h --dir $D > release_logs/q21_agg_k$h.out 2>&1; done
step hybrid_acc $D/HYBRID_ACC.json python $B/hybrid_accuracy.py --dir $D
for h in 10 20 50; do for s in 0 1 2; do
  step deeplob_tfnb_k${h}_s$s $B/deeplob_check_futurelabels_tfnb_k${h}_s$s.json python $B/deeplob_check.py --horizon $h \
    --arch tf_nb --seq 100 --lr 1e-4 --eps 1e-7 --bs 128 --class_weight 0 --clip 0 --select loss --patience 20 \
    --max_epochs 200 --minutes 300 --seed $s --tag futurelabels_tfnb_k${h}_s$s
done; done
echo "[$(date '+%F %T')] queue done" >> $Q
