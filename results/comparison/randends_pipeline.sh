#!/bin/bash
# 1) fixed MPC baseline for the rho comparison  2) random-endpoint MPC data  3) 4 SAC runs  4) comparison
cd "$(dirname "$0")/../.."   # repo root
PY=.venv/bin/python
TRAIN="-u -m training.train --layout random --seed 0 --total-steps 5000000 --device cuda --cuda-graph --threads 2"
set -x
$PY $TRAIN --rho 0 > /dev/null 2>&1 &                          # needs no MPC data: start now
F=results/runs; FE=_random_fixedends
$PY -m experiments.compare --runs $F/sac_rho0${FE}_cudagraph_seed0 $F/sac_rho0.25${FE}_seed0 $F/sac_rho0.5${FE}_seed0 \
    $F/sac_rho0.75${FE}_seed0 --out results/comparison/compare_rhos.npz > results/comparison/compare_rhos.txt 2>&1
$PY -m experiments.plot_rhos
$PY -m experiments.generate_mpc_data --random-endpoints --episodes 2500 --out data/mpc_dataset_randends.npz \
    > data/mpc_dataset_randends.log 2>&1
for rho in 0.25 0.5 0.75; do
    $PY $TRAIN --rho $rho --mpc-data data/mpc_dataset_randends.npz > /dev/null 2>&1 &
done
wait
$PY -m experiments.compare --runs $F/sac_rho{0,0.25,0.5,0.75}_random_seed0 \
    --out results/comparison/compare_randends.npz > results/comparison/compare_randends.txt 2>&1
echo DONE
