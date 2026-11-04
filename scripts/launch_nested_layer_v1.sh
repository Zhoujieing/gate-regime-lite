#!/bin/bash
set -euo pipefail
cd /home/wyj/test/idea1/gate_regime_lite
task_root=experiments/qwen25_halueval_nested_v1
mkdir -p "$task_root"
if [ -f "$task_root/worker.pid" ]; then
 read -r task_pid < "$task_root/worker.pid"
 if kill -0 "$task_pid" 2>/dev/null; then printf 'Worker already running: %s\n' "$task_pid";exit 1;fi
fi
setsid /bin/bash /home/wyj/test/idea1/gate_regime_lite/scripts/nested_layer_worker_v1.sh > "$task_root/worker.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "$task_root/worker.pid"
printf 'Started nested-layer worker PID %s; log: %s/worker.log\n' "$!" "$task_root"
