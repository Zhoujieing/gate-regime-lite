#!/bin/bash
set -euo pipefail
cd /home/wyj/test/idea1/gate_regime_lite
task_stage=${1:-}
case "$task_stage" in smoke|pilot|full) ;; *) printf 'Usage: %s {smoke|pilot|full}\n' "$0" >&2; exit 2;; esac
export GRM_GPU_ID=${GRM_GPU_ID:-2}
task_root="experiments/qwen25_halueval_detection_v1/$task_stage"
mkdir -p "$task_root"
if [ -f "$task_root/worker.pid" ]; then
    read -r task_pid < "$task_root/worker.pid"
    if kill -0 "$task_pid" 2>/dev/null; then printf 'Worker already running: %s\n' "$task_pid"; exit 1; fi
fi
setsid /bin/bash /home/wyj/test/idea1/gate_regime_lite/scripts/run_qwen25_halueval_detection_v1.sh "$task_stage" > "$task_root/worker.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "$task_root/worker.pid"
printf 'Started %s PID %s; log: %s/worker.log\n' "$task_stage" "$!" "$task_root"
