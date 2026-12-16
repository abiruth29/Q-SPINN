#!/usr/bin/env bash
# q18: FI-2010 reruns on the corrected day split (train days 1-6, validate day 7), plus the same models on the 40 raw
# order-book columns only (same inputs as DeepLOB). One GPU job at a time; finished steps are skipped, so it can be re-run.
cd "$(dirname "$0")/.." || exit 1
Q=release_logs/q18_queue.log; B=experiments/exp_B_hybrid_fi2010
step() { local name=$1 done=$2; shift 2; [ -e "$done" ] && return
         echo "[$(date '+%F %T')] START $name" >> $Q; "$@" > release_logs/q18_$name.out 2>&1
         echo "[$(date '+%F %T')] END   $name rc=$?" >> $Q; }
run() { # dir features horizon seed
  export QSPINN_N_FEATURES=$2; local d=$B/$1; mkdir -p $d
  step $1_train_k$3_s$4 $d/RESULTS_k$3_s$4.md python $B/train.py --horizon $3 --seed $4 --out_dir $d
  step $1_study_k$3_s$4 $d/seed_study_k$3_s$4.json python $B/seed_study.py --horizon $3 --seed $4 --dir $d --weights $d/qspinn_fi2010_k$3_s$4.pt
  python $B/aggregate_seeds.py --horizon $3 --dir $d > /dev/null 2>&1; export QSPINN_N_FEATURES=144; }
echo "[$(date '+%F %T')] queue begins" >> $Q
for s in 0 1 2 3 4; do run daysplit 144 10 $s; run daysplit_f40 40 10 $s; done
for s in 0 1 2 3 4; do run daysplit 144 20 $s; run daysplit 144 50 $s; done
step hybrid_acc $B/daysplit/HYBRID_ACC.json python $B/hybrid_accuracy.py --dir $B/daysplit
for h in 10 20 50; do for s in 0 1 2; do
  step deeplob_tfnb_k${h}_s$s $B/deeplob_check_daysplit_tfnb_k${h}_s$s.json python $B/deeplob_check.py --horizon $h \
    --arch tf_nb --seq 100 --lr 1e-4 --eps 1e-7 --bs 128 --class_weight 0 --clip 0 --select loss --patience 20 \
    --max_epochs 200 --minutes 300 --seed $s --tag daysplit_tfnb_k${h}_s$s
done; done
echo "[$(date '+%F %T')] queue done" >> $Q
