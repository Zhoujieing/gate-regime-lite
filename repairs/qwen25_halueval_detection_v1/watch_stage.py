"""Read-only heartbeat monitor; does not edit experiment configuration."""
import json,os,subprocess,time
from datetime import datetime,timezone
from pathlib import Path
r=Path(__file__).resolve().parents[2]/'experiments/qwen25_halueval_detection_v1/full'
pid=int((r/'worker.pid').read_text());archive=r.parent/'monitoring.jsonl'
while True:
 status=json.loads((r/'results/status.json').read_text())
 log=(r/'worker.log').read_text()
 value={'observed_utc':datetime.now(timezone.utc).isoformat(),'process_visibility':'not_checked_across_sandbox','status':status,
        'error_markers':[s for s in ['Traceback','ERROR qa-','OutOfMemoryError','CUDA error'] if s in log],
        'metrics_ready':(r/'results/evaluation/metrics.csv').exists(),
        'exit':json.loads((r/'exit.json').read_text()) if (r/'exit.json').exists() else None}
 with archive.open('a') as f:f.write(json.dumps(value)+'\n')
 print(json.dumps(value),flush=True)
 if value['exit'] is not None:break
 time.sleep(40)
