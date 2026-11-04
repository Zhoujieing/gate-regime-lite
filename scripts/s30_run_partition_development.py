#!/usr/bin/env python
"""Run the frozen 32-case development stage; no confirmation option."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from grm.partition_development import main
if __name__=="__main__":main()
