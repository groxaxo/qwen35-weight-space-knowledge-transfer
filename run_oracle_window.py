#!/usr/bin/env python3
"""Run causal tests and then compile their accepted targets under one guard."""
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parent
for args in [('oracle_stage.py','--run'),('fit_memories.py','--all')]:
    result=subprocess.run([sys.executable,*args],cwd=root,check=False)
    if result.returncode:raise SystemExit(result.returncode)
