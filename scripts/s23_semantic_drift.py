#!/usr/bin/env python
"""Protocol v2 entry point. Legacy outputs are preserved; see REPAIR_REPORT.md."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from grm.experiment_v2 import main
from grm.measurements import measure_sequence, trajectory_metrics

if __name__ == "__main__":
    main("semantic")
