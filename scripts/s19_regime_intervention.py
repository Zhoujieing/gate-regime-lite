#!/usr/bin/env python
"""Protocol v2 entry point. Legacy outputs are preserved; see REPAIR_REPORT.md."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from grm.generation import RegimeMonitor, generate_with_monitor, _get_regime_from_capture
from grm.intervention_experiment import main

if __name__ == "__main__":
    main("generation")
