#!/bin/bash
# Preparation-only in the current session; launch explicitly by choosing a stage.
set -euo pipefail
cd /home/wyj/test/idea1/gate_regime_lite
task_stage=${1:-}
case "$task_stage" in
    smoke) task_pairs=20 ;;
    pilot) task_pairs=1000 ;;
    full) task_pairs=0 ;;
    *) printf 'Usage: bash %s {smoke|pilot|full} [--analyze-only]\n' "$0" >&2; exit 2 ;;
esac
task_flags=()
if [ "${2:-}" = '--analyze-only' ]; then task_flags+=(--analyze-only)
elif [ -n "${2:-}" ]; then printf 'Unknown argument: %s\n' "$2" >&2; exit 2
fi
if [ "$#" -gt 2 ]; then printf 'Too many arguments\n' >&2; exit 2; fi
export CUDA_VISIBLE_DEVICES=${GRM_GPU_ID:-2}
export HF_HUB_OFFLINE=1 USE_TF=0 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLCONFIGDIR=/tmp/grm-mpl
task_python=/home/wyj/miniconda3/envs/iti/bin/python
task_root="experiments/qwen25_halueval_detection_v1/$task_stage"
mkdir -p "$task_root"
task_started_seconds=$SECONDS
trap 'task_exit_code=$?; printf "{\"exit_code\": %d, \"elapsed_seconds\": %d}\n" "$task_exit_code" "$((SECONDS-task_started_seconds))" > "$task_root/exit.json.tmp"; mv "$task_root/exit.json.tmp" "$task_root/exit.json"' EXIT
"$task_python" - <<'PY'
import hashlib,json
from pathlib import Path
cfg=json.loads(Path('configs/qwen25_7b_halueval_detection_v1.json').read_text())
assert hashlib.sha256(Path(cfg['halueval_path']).read_bytes()).hexdigest()==cfg['halueval_expected_sha256'],'frozen QA data changed'
model=Path(cfg['model_name']);spec=json.loads((model/'config.json').read_text())
assert spec['num_hidden_layers']==28 and spec['model_type']=='qwen2'
assert cfg['layer_ids']==[20] and cfg['monitor_layer']==20
index=json.loads((model/'model.safetensors.index.json').read_text())
assert all((model/f).is_file() for f in set(index['weight_map'].values()))
print('PREFLIGHT: local model/config/data checks passed; no weights loaded during preflight.',flush=True)
PY
"$task_python" -u scripts/s18_regime_monitor.py \
    --config configs/qwen25_7b_halueval_detection_v1.json \
    --subtask qa --n-pairs "$task_pairs" \
    --max-new 512 --head-k 3 --window 10 --np-loop-thresh 0.20 \
    --seed 1701 --rounds 2000 --gpu-id "$CUDA_VISIBLE_DEVICES" \
    --workdir "$task_root" "${task_flags[@]}"
