#!/usr/bin/env bash
# Review-12 unattended queue (one heavy job at a time: 16 GB RAM). Each step logs to release_logs/q12_*.out;
# a failing step does not stop the queue. Progress lines go to release_logs/q12_queue.log.
cd "$(dirname "$0")/.." || exit 1
Q=release_logs/q12_queue.log
step() { local name=$1; shift; echo "[$(date '+%F %T')] START $name" >> $Q
         "$@" > release_logs/q12_$name.out 2>&1; echo "[$(date '+%F %T')] END   $name rc=$?" >> $Q; }
B=experiments/exp_B_hybrid_fi2010
C=experiments/exp_C_multi_asset_binance

# wait for the already-running FI-2010 seed 1 training (Windows PID passed as $1)
if [ -n "$1" ]; then while tasklist //FI "PID eq $1" | grep -q python; do sleep 30; done; fi
echo "[$(date '+%F %T')] queue v2 begins (waited for PID $1)" >> $Q

step seedstudy_s2 python $B/seed_study.py --horizon 10 --seed 2 --weights $B/qspinn_fi2010_k10_s2.pt
# re-run seeds 0/1 with the added routed-vs-dense-heavy paired test
step seedstudy_s0 python $B/seed_study.py --horizon 10 --seed 0 --weights $B/qspinn_fi2010_k10_s0.pt
step seedstudy_s1 python $B/seed_study.py --horizon 10 --seed 1 --weights $B/qspinn_fi2010_k10_s1.pt
step aggregate_3  python $B/aggregate_seeds.py --horizon 10
# latency A/B (original SNN loop vs fast path) on the existing Exp C weights, single data build
step latency_ab   python $C/routing_study.py --weights $C/qspinn_binance_multi_asset.pt --phase latency --ab \
                  --out $C/latency_ab_s0_mean.json
# label confound: last-trade price series, 20 epochs per stage, then the same routing analysis
step trainC_last  python experiments/run_unattended_suite.py --only-binance --price_mode last --epochs 20
step routingC_last python $C/routing_study.py --weights experiments/runs/exp_C_last_e20/qspinn_binance_multi_asset.pt \
                  --phase analysis --price_mode last --out $C/routing_study_s0_last_e20.json
step trainB_s3    python $B/train.py --horizon 10 --seed 3
step seedstudy_s3 python $B/seed_study.py --horizon 10 --seed 3 --weights $B/qspinn_fi2010_k10_s3.pt
step trainB_s4    python $B/train.py --horizon 10 --seed 4
step seedstudy_s4 python $B/seed_study.py --horizon 10 --seed 4 --weights $B/qspinn_fi2010_k10_s4.pt
step aggregate_5  python $B/aggregate_seeds.py --horizon 10
step opcounts_B   python experiments/op_counts.py --exp B --rates $B/seed_study_k10_s0.json --out $B/op_counts_k10_s0.json
# equal-budget mean-price reference for the last-price run (same 20 epochs)
step trainC_mean_e20 python experiments/run_unattended_suite.py --only-binance --epochs 20
step routingC_mean_e20 python $C/routing_study.py --weights experiments/runs/exp_C_e20/qspinn_binance_multi_asset.pt \
                  --phase analysis --price_mode mean --out $C/routing_study_s0_mean_e20.json
echo "[$(date '+%F %T')] queue done" >> $Q
