#!/usr/bin/env python
"""Protocol v2. Preserved originals: repairs/pre_v2_sources. See REPAIR_REPORT.md."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from grm.experiment_v2 import main

if __name__ == "__main__":
    main("online_vs_offline")
