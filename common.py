"""Small atomic, hash-checked experiment I/O; no model execution."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 << 20), b''):
            h.update(b)
    return h.hexdigest()

def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text())

def jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]

def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False, encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno()); name = f.name
    os.replace(name, path)

def atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('wb', dir=path.parent, delete=False) as f:
        np.savez_compressed(f, **arrays)
        f.flush(); os.fsync(f.fileno()); name = f.name
    os.replace(name, path)

def load_npz(path):
    with np.load(path, allow_pickle=False) as f:
        return {k:f[k].copy() for k in f.files}

def announce(**values):
    print(json.dumps(values, ensure_ascii=False, allow_nan=False), flush=True)

def variants(record):
    return record['variants']

def source_contract():
    files = ['experiment.json', 'runtime.py', 'scoring.py']
    return {name:digest(ROOT/name) for name in files}

class CaptureCache:
    def __init__(self, role, config):
        self.role = role
        self.root = ROOT/'runs'/'cache'/role
        self.root.mkdir(parents=True, exist_ok=True)
        self.contract = dict(source_contract(), model_revision=config[role+'_revision'])

    def paths(self, record, variant, supported):
        name = record['id']+'__'+variant['id']+('__supported' if supported else '__bare')
        return self.root/(name+'.json'), self.root/(name+'.npz')

    def get(self, record, variant, supported=False, runtime=None, capture=True):
        path, state_path = self.paths(record, variant, supported)
        contract = dict(self.contract, record=canonical_hash(record), variant=variant['id'],
                        supported=bool(supported), capture=bool(capture))
        if path.exists():
            value = read_json(path)
            if value.get('contract') != contract or not value.get('complete'):
                raise RuntimeError(f'Stale or incomplete capture cache: {path}')
            if capture and (not state_path.exists() or digest(state_path) != value['states_sha256']):
                raise RuntimeError(f'Capture bytes failed verification: {path}')
            result = value['result'].copy()
            if capture: result['states'] = load_npz(state_path)
            return result
        if runtime is None:
            raise FileNotFoundError(path)
        result = runtime.generate(record, variant, supported=supported, capture=capture,
                                  max_new_tokens=32)
        value = {'contract':contract, 'complete':True}
        states = result.pop('states', None)
        if capture:
            if states is None: raise RuntimeError('Missing captured states')
            if self.role == 'teacher':
                states = {k:v for k,v in states.items() if k.startswith('h')}
            if not all(np.isfinite(v).all() for v in states.values()):
                raise RuntimeError('Nonfinite captured states')
            atomic_npz(state_path, **states)
            value['states_sha256'] = digest(state_path)
        value['result'] = result
        atomic_json(path, value)
        if capture: result['states'] = states
        return result
