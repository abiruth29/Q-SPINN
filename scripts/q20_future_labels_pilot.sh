#!/usr/bin/env bash
# q20: pilot on FI-2010 with future-only labels (scripts/build_fi2010_future_labels.py), 40 raw features.
# SEEDS="0" by default; finished steps are skipped, so SEEDS="0 1 2 3 4" extends the pilot to the full set.
cd "$(dirname "$0")/.." || exit 1
Q=release_logs/q20_queue.log; B=experiments/exp_B_hybrid_fi2010; D=$B/futurelabels_f40
export QSPINN_N_FEATURES=40 QSPINN_SETUP2_PATH=data/reference/fi2010/fi2010_setup2_future_labels.parquet; mkdir -p $D
step() { local name=$1 done=$2; shift 2; [ -e "$done" ] && return
         echo "[$(date '+%F %T')] START $name" >> $Q; "$@" > release_logs/q20_$name.out 2>&1; local rc=$?
         echo "[$(date '+%F %T')] END   $name rc=$rc" >> $Q; }
echo "[$(date '+%F %T')] queue begins" >> $Q
for s in ${SEEDS:-0}; do for h in 10 20 50; do
  step train_k${h}_s$s $D/RESULTS_k${h}_s$s.md python $B/train.py --horizon $h --seed $s --out_dir $D
  step study_k${h}_s$s $D/seed_study_k${h}_s$s.json python $B/seed_study.py --horizon $h --seed $s --dir $D --weights $D/qspinn_fi2010_k${h}_s$s.pt
done; done
echo "[$(date '+%F %T')] queue done" >> $Q
