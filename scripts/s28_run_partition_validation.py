#!/usr/bin/env python
"""Run the frozen partition protocol, stopping at any failed gate."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from grm.partition_experiment import main
if __name__=="__main__":main()
