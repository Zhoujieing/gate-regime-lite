#!/bin/bash
set -euo pipefail
cd /home/wyj/test/idea1/gate_regime_lite
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 USE_TF=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false MPLCONFIGDIR=/tmp/grm-mpl
task_root=experiments/qwen25_halueval_nested_v1
task_python=/home/wyj/miniconda3/envs/iti/bin/python
task_started_seconds=$SECONDS
task_stage=analyze
trap 'task_exit_code=$?; printf "{\"exit_code\": %d, \"stage\": \"%s\", \"elapsed_seconds\": %d, \"GPU_forwards_on_resume\": 0}\n" "$task_exit_code" "$task_stage" "$((SECONDS-task_started_seconds))" > "$task_root/analysis_resume_exit.json.tmp"; mv "$task_root/analysis_resume_exit.json.tmp" "$task_root/analysis_resume_exit.json"; cp "$task_root/analysis_resume_exit.json" "$task_root/exit.json"' EXIT
"$task_python" -u scripts/s33_nested_layer_detection.py --stage analyze --gpu-id 2
printf '{"exit_code": 0, "CPU_only": true}\n' > "$task_root/analyze_exit.json"
task_stage=independent_verification
"$task_python" -u repairs/qwen25_halueval_nested_v1/verify_results.py
task_stage=write_report
"$task_python" -u repairs/qwen25_halueval_nested_v1/write_report.py
task_stage=complete
