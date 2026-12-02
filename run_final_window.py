#!/usr/bin/env python3
"""Frozen final test, strict complete export, and fresh-process exact replay."""
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parent
for args in [('evaluate.py','--test'),('export_checkpoint.py',),('replay.py',)]:
    result=subprocess.run([sys.executable,*args],cwd=root,check=False)
    if result.returncode:raise SystemExit(result.returncode)
