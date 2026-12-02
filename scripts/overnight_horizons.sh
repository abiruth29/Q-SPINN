#!/usr/bin/env bash
# Review-13 unattended queue: FI-2010 k=20 / k=50 multi-seed (v3.1 protocol) + DeepLOB at 100-step windows.
# One heavy job at a time (16 GB RAM). Each step logs to release_logs/q13_*.out; a failing step does not stop
# the queue. Progress lines go to release_logs/q13_queue.log.
# Ordered so that an early cutoff still leaves usable results:
#   phase 1: seeds 0-2 at k=20 and k=50 + 3-seed summaries   (~4.6 h)
#   phase 2: DeepLOB seq-100, seeds 0-2, 20 min each           (~1.1 h)
#   phase 3: seeds 3-4 at k=20 and k=50 + 5-seed summaries    (~3.0 h)
cd "$(dirname "$0")/.." || exit 1
Q=release_logs/q13_queue.log
step() { local name=$1; shift; echo "[$(date '+%F %T')] START $name" >> $Q
         "$@" > release_logs/q13_$name.out 2>&1; echo "[$(date '+%F %T')] END   $name rc=$?" >> $Q; }
B=experiments/exp_B_hybrid_fi2010
seed_run() {  # horizon seed
  step train_k$1_s$2 python $B/train.py --horizon $1 --seed $2
  step study_k$1_s$2 python $B/seed_study.py --horizon $1 --seed $2 --weights $B/qspinn_fi2010_k$1_s$2.pt
}
echo "[$(date '+%F %T')] queue begins" >> $Q

for s in 0 1 2; do seed_run 20 $s; seed_run 50 $s; done
step aggregate_k20_3 python $B/aggregate_seeds.py --horizon 20
step aggregate_k50_3 python $B/aggregate_seeds.py --horizon 50

for s in 0 1 2; do
  step deeplob_seq100_s$s python $B/deeplob_check.py --seq 100 --minutes 20 --seed $s --tag seq100_s$s
done

for s in 3 4; do seed_run 20 $s; seed_run 50 $s; done
step aggregate_k20_5 python $B/aggregate_seeds.py --horizon 20
step aggregate_k50_5 python $B/aggregate_seeds.py --horizon 50
echo "[$(date '+%F %T')] queue done" >> $Q
