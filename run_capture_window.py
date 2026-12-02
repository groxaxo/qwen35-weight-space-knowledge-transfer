#!/usr/bin/env python3
"""Bounded subprocess sequence, invoked inside the service restoration guard."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

p=argparse.ArgumentParser();p.add_argument('role',choices=['teacher','student']);a=p.parse_args()
root=Path(__file__).resolve().parent
began=time.monotonic()
for script in ['smoke.py','capture.py']:
    result=subprocess.run([sys.executable,str(root/script),a.role],cwd=root,check=False)
    if result.returncode:
        raise SystemExit(result.returncode)
print(json.dumps({'capture_window_complete':a.role,'seconds':time.monotonic()-began}),flush=True)
