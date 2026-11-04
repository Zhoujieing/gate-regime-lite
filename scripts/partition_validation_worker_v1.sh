#!/bin/bash
set -u
cd /home/wyj/test/idea1/gate_regime_lite
export CUDA_VISIBLE_DEVICES=2
export USE_TF=0
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MPLCONFIGDIR=/tmp/grm-mpl
/home/wyj/miniconda3/envs/iti/bin/python -u scripts/s28_run_partition_validation.py --gpu-id 2 --through confirmation
task_exit_code=$?
printf '{"exit_code": %d}\n' "$task_exit_code" > experiments/partition_validation_v1/exit.json.tmp
mv experiments/partition_validation_v1/exit.json.tmp experiments/partition_validation_v1/exit.json
exit "$task_exit_code"
