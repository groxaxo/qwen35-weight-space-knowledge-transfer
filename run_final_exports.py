#!/usr/bin/env python3
"""One bounded window for frozen testing and two independently loaded exports."""
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
for command in [('run_final_window.py',),
                ('export_full_model.py','--build'),
                ('export_full_model.py','--replay'),
                ('audit_results.py',)]:
    result = subprocess.run([sys.executable,*command],cwd=root,check=False)
    if result.returncode:
        raise SystemExit(result.returncode)
