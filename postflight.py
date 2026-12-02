#!/usr/bin/env python3
"""Read-only model/service checks after all experiment windows have closed."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import urllib.request
from zoneinfo import ZoneInfo

from common import ROOT, atomic_json, digest, read_json

def run(args):
    environment = os.environ.copy()
    runtime_directory = f'/run/user/{os.getuid()}'
    environment.update(XDG_RUNTIME_DIR=runtime_directory,
                       DBUS_SESSION_BUS_ADDRESS=f'unix:path={runtime_directory}/bus')
    return subprocess.check_output(args, text=True, timeout=30, env=environment).strip()

def main():
    journal = read_json(ROOT/'runs/service_window.json')
    if not journal.get('restore_complete'):
        raise RuntimeError('The last service window has not finished restoring services')
    config = read_json(ROOT/'experiment.json')
    initial = read_json(ROOT/'runs/preflight.json')
    model_files = {}
    for role, files in initial['models'].items():
        model_files[role] = {}
        for name, expected in files.items():
            actual = digest(Path(config[role+'_path'])/name)
            model_files[role][name] = {'expected_sha256': expected, 'actual_sha256': actual,
                                      'unchanged': actual == expected}
    services = {}
    urls = {
        os.environ.get('QWEN_WSP_SERVICE_A', 'example-gpu-service-a.service'):
            os.environ.get('QWEN_WSP_HEALTH_A', 'http://127.0.0.1:18801/health'),
        os.environ.get('QWEN_WSP_SERVICE_B', 'example-gpu-service-b.service'):
            os.environ.get('QWEN_WSP_HEALTH_B', 'http://127.0.0.1:18979/v1/health'),
    }
    for unit, url in urls.items():
        state = dict(line.split('=',1) for line in run(
            ['systemctl','--user','show',unit,'--property=ActiveState,SubState']).splitlines())
        try:
            with urllib.request.urlopen(url, timeout=15) as response:
                status = response.status
        except Exception as exc:
            status = None
            error = str(exc)
        services[unit] = {'active_state': state.get('ActiveState'), 'sub_state': state.get('SubState'),
                          'http_url': url, 'http_status': status,
                          'healthy': state.get('ActiveState') == 'active' and status == 200}
        if status is None:
            services[unit]['error'] = error
    raw = run(['nvidia-smi','--query-gpu=name,memory.used,memory.free','--format=csv,noheader,nounits'])
    gpu_name, used, free = [field.strip() for field in raw.splitlines()[0].split(',')]
    pids_text = run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'])
    experiment_pids = []
    for text in pids_text.splitlines():
        if not text.strip().isdigit():
            continue
        pid = int(text.strip())
        try:
            args = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\x00',b' ').decode(errors='replace')
            cwd = Path(f'/proc/{pid}/cwd').resolve()
        except (OSError,PermissionError):
            continue
        if str(ROOT) in args or cwd == ROOT:
            experiment_pids.append(pid)
    now = datetime.now(timezone.utc)
    unchanged = all(info['unchanged'] for files in model_files.values() for info in files.values())
    restored = all(info['healthy'] for info in services.values())
    result = {'complete': True, 'verified_at_utc': now.isoformat(),
              'verified_at_nzdt': now.astimezone(ZoneInfo('Pacific/Auckland')).isoformat(),
              'base_models_unchanged': unchanged, 'base_model_files': model_files,
              'service_restoration': services, 'all_original_services_restored': restored,
              'no_experiment_gpu_processes': not experiment_pids,
              'remaining_experiment_gpu_pids': experiment_pids,
              'production_service_deployed': False,
              'gpu': {'name': gpu_name,'memory_used_mib': int(used),'memory_free_mib': int(free)},
              'selected_exports': {'text': str(ROOT/'exports/qwen35_08b_revised_transfer'),
                                   'full': str(ROOT/'exports/qwen35_08b_revised_full')},
              'last_service_journal_sha256': digest(ROOT/'runs/service_window.json')}
    atomic_json(ROOT/'runs/postflight.json', result)
    print(json.dumps({key:result[key] for key in ('complete','base_models_unchanged',
        'all_original_services_restored','no_experiment_gpu_processes','gpu')}),flush=True)
    if not (unchanged and restored and not experiment_pids):
        raise RuntimeError('Postflight checks require attention; see runs/postflight.json')

if __name__ == '__main__':
    main()
