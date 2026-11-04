#!/bin/bash
set -euo pipefail
cd /home/wyj/test/idea1/gate_regime_lite
task_root=experiments/qwen25_halueval_nested_v1
if [ -f "$task_root/analysis_resume.pid" ]; then
 read -r task_pid < "$task_root/analysis_resume.pid"
 if kill -0 "$task_pid" 2>/dev/null; then printf 'CPU resume already running: %s\n' "$task_pid";exit 1;fi
fi
setsid /bin/bash /home/wyj/test/idea1/gate_regime_lite/repairs/qwen25_halueval_nested_v1/resume_analysis.sh > "$task_root/analysis_resume_v1.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "$task_root/analysis_resume.pid"
printf 'Started CPU-only analysis and independent audit PID %s; log: %s/analysis_resume_v1.log\n' "$!" "$task_root"
