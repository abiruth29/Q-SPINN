#!/usr/bin/env bash
# q19: the 40-feature models at k=20 and k=50 (5 seeds each), then their accuracies at all horizons. Waits for q18 to
# log "queue done" so only one job uses the GPU. Finished steps are skipped, so it can be re-run.
cd "$(dirname "$0")/.." || exit 1
Q=release_logs/q19_queue.log; B=experiments/exp_B_hybrid_fi2010; D=$B/daysplit_f40
echo "[$(date '+%F %T')] waiting for q18" >> $Q
until grep -q "queue done" release_logs/q18_queue.log; do sleep 60; done
export QSPINN_N_FEATURES=40; mkdir -p $D
step() { local name=$1 done=$2; shift 2; [ -e "$done" ] && return
         echo "[$(date '+%F %T')] START $name" >> $Q; "$@" > release_logs/q19_$name.out 2>&1
         echo "[$(date '+%F %T')] END   $name rc=$?" >> $Q; }
echo "[$(date '+%F %T')] queue begins" >> $Q
for s in 0 1 2 3 4; do for h in 20 50; do
  step train_k${h}_s$s $D/RESULTS_k${h}_s$s.md python $B/train.py --horizon $h --seed $s --out_dir $D
  step study_k${h}_s$s $D/seed_study_k${h}_s$s.json python $B/seed_study.py --horizon $h --seed $s --dir $D --weights $D/qspinn_fi2010_k${h}_s$s.pt
  python $B/aggregate_seeds.py --horizon $h --dir $D > /dev/null 2>&1
done; done
step hybrid_acc $D/HYBRID_ACC.json python $B/hybrid_accuracy.py --dir $D
echo "[$(date '+%F %T')] queue done" >> $Q
