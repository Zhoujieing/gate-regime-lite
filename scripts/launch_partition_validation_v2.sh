#!/bin/bash
set -euo pipefail
cd /home/wyj/test/idea1/gate_regime_lite
mkdir -p experiments/partition_validation_v2
if [ -f experiments/partition_validation_v2/worker.pid ]; then
    read -r task_pid < experiments/partition_validation_v2/worker.pid
    if kill -0 "$task_pid" 2>/dev/null; then
        printf 'Worker already running: %s\n' "$task_pid"
        exit 1
    fi
fi
setsid /bin/bash /home/wyj/test/idea1/gate_regime_lite/scripts/partition_validation_worker_v2.sh > experiments/partition_validation_v2/worker.log 2>&1 < /dev/null &
printf '%s\n' "$!" > experiments/partition_validation_v2/worker.pid
printf 'Started PID %s; log: experiments/partition_validation_v2/worker.log\n' "$!"
