#!/bin/bash
set -euo pipefail
cd /home/wyj/test/idea1/gate_regime_lite
export CUDA_VISIBLE_DEVICES=2 USE_TF=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLCONFIGDIR=/tmp/grm-mpl
task_root=experiments/qwen25_halueval_nested_v1
task_python=/home/wyj/miniconda3/envs/iti/bin/python
task_stage=collect
task_started_seconds=$SECONDS
trap 'task_exit_code=$?; printf "{\"exit_code\": %d, \"stage\": \"%s\", \"elapsed_seconds\": %d}\n" "$task_exit_code" "$task_stage" "$((SECONDS-task_started_seconds))" > "$task_root/exit.json.tmp"; mv "$task_root/exit.json.tmp" "$task_root/exit.json"' EXIT
"$task_python" -u scripts/s33_nested_layer_detection.py --stage collect --gpu-id 2
printf '{"exit_code": 0}\n' > "$task_root/collect_exit.json"
task_stage=analyze
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$task_python" -u scripts/s33_nested_layer_detection.py --stage analyze --gpu-id 2
printf '{"exit_code": 0}\n' > "$task_root/analyze_exit.json"
