#!/usr/bin/env bash
# Resume of overnight_horizons.sh after the 2 Dec 14:04 pause: phase 3 (k=20/k=50 seeds 3-4 + 5-seed summaries),
# then DeepLOB with the paper's training settings (was scripts/after_queue_deeplob_paper.sh). One job at a time.
# train.py resumes k=20 s3 from checkpoint_k20_s3.pt.
cd "$(dirname "$0")/.." || exit 1
Q=release_logs/q13_queue.log
step() { local name=$1; shift; echo "[$(date '+%F %T')] START $name" >> $Q
         "$@" > release_logs/q13_$name.out 2>&1; echo "[$(date '+%F %T')] END   $name rc=$?" >> $Q; }
B=experiments/exp_B_hybrid_fi2010
seed_run() {
  step train_k$1_s$2 python $B/train.py --horizon $1 --seed $2
  step study_k$1_s$2 python $B/seed_study.py --horizon $1 --seed $2 --weights $B/qspinn_fi2010_k$1_s$2.pt
}
echo "[$(date '+%F %T')] queue resumed (phase 3 + paper-settings DeepLOB)" >> $Q
for s in 3 4; do seed_run 20 $s; seed_run 50 $s; done
step aggregate_k20_5 python $B/aggregate_seeds.py --horizon 20
step aggregate_k50_5 python $B/aggregate_seeds.py --horizon 50
step deeplob_paper_s0 python $B/deeplob_check.py --seq 100 --lr 0.01 --eps 1 --bs 32 --class_weight 0 \
  --clip 0 --select acc --patience 20 --max_epochs 200 --minutes 600 --seed 0 --tag paper_s0
echo "[$(date '+%F %T')] queue done" >> $Q
