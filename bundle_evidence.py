#!/usr/bin/env python3
"""Package completed evidence without duplicating models or capture matrices."""
import base64
import hashlib
import json
from pathlib import Path
import zipfile

from common import ROOT, atomic_json, digest, read_json

def main():
    for name in ['test_results.json','export_replay.json','independent_audit.json','postflight.json']:
        if not read_json(ROOT/'runs'/name).get('complete'):
            raise RuntimeError('Evidence is incomplete: '+name)
    if not (ROOT/'RESULTS.md').is_file():
        raise RuntimeError('Measured results report is required')
    files = {}
    def include(path, relative=None):
        path = Path(path)
        if path.is_file():
            key = relative or str(path.relative_to(ROOT))
            if Path(key).is_absolute() or '..' in Path(key).parts:
                raise RuntimeError('Unsafe archive member')
            files[key] = path
    for path in ROOT.iterdir():
        if path.is_file() and path.suffix in {'.py','.json','.md'}:
            include(path)
    for folder in ['tests','data','official_processor_assets']:
        for path in (ROOT/folder).rglob('*'):
            if '__pycache__' not in path.parts and path.is_file() and path.suffix != '.pyc':
                include(path)
    skipped = {'selection_incomplete.json','teacher_eligible_preview.json'}
    for path in (ROOT/'runs').glob('*.json'):
        if path.name not in skipped:
            include(path)
    for path in (ROOT/'runs/memories').glob('*'):
        if path.suffix in {'.npz','.json'}:
            include(path)
    for stage in ['validation','test']:
        for path in (ROOT/'runs'/stage).glob('generic_probe_*.json'):
            include(path)
    for name in ['qwen35_08b_revised_transfer','qwen35_08b_revised_full']:
        include(ROOT/'exports'/name/'experiment_manifest.json', 'checkpoint_manifests/'+name+'.json')
    previous = Path(read_json(ROOT/'runs/refinement_origin.json')['previous_root'])
    for name in ['evaluate.py','keyed_memory.py','fit_memories.py','README.md','METHOD_REVISED.md']:
        include(previous/name,'prior_v2/'+name)
    for name in ['selection.json','selection_hash.json','validation_results.json','candidates.json',
                 'service_window_validation.json','full_export.json']:
        include(previous/'runs'/name,'prior_v2/runs/'+name)
    inventory = {name:{'bytes':path.stat().st_size,'sha256':digest(path)} for name,path in sorted(files.items())}
    manifest = {'schema_version':1,'complete':True,'experiment_root':str(ROOT),
                'files':inventory,'file_count':len(inventory),
                'omitted':[
                    {'scope':'Official base model and complete exported checkpoint payloads',
                     'reason':'Multi-gigabyte model files remain on .54; verified file/tensor manifests are included.'},
                    {'scope':'runs/cache, runs/maps numerical NPZ, runs/oracle_targets.npz, runs/base_mlp_*.npz, runs/generic_fit_anchors.npz',
                     'reason':'Large reproducible capture/fit inputs remain on .54. Code, source data, provenance and expected hashes are included.'},
                    {'scope':'Per-generation caches',
                     'reason':'Complete aggregate predictions and score details are included in the validation, test and replay reports.'},
                    {'scope':'Raw upstream CounterFact/WikiText downloads and installed dependencies',
                     'reason':'Pinned source URLs, revisions, hashes and attribution are included.'}],
                'reproduction_note':'Run the audit and model replay in the retained complete .54 directory. The portable package is an evidence/source/patch archive; regenerating omitted captures requires the pinned base models and runtime.'}
    staging = ROOT/'delivery'; staging.mkdir(exist_ok=True)
    archive = staging/'qwen35_4b_to_08b_revised_evidence.zip'
    if archive.exists():
        raise FileExistsError('Refusing to replace an existing delivered evidence archive')
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as output:
        output.writestr('EVIDENCE_MANIFEST.json',json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
        for name,path in sorted(files.items()):
            output.write(path,name)
    raw = archive.read_bytes()
    chunks = []
    for index,offset in enumerate(range(0,len(raw),48*1024)):
        piece = raw[offset:offset+48*1024]
        path = staging/f'evidence_part_{index:04d}.b64'
        path.write_text(base64.b64encode(piece).decode()+'\n')
        chunks.append({'index':index,'file':path.name,'bytes':len(piece),
                       'sha256':hashlib.sha256(piece).hexdigest(),'base64_sha256':digest(path)})
    receipt = {'complete':True,'archive':str(archive),'bytes':len(raw),'sha256':digest(archive),
               'file_count':len(inventory),'chunks':chunks}
    atomic_json(staging/'transfer_manifest.json',receipt)
    print(json.dumps({key:receipt[key] for key in ['complete','archive','bytes','sha256','file_count']},
                     ensure_ascii=False),flush=True)
    print(json.dumps({'chunks':len(chunks)}),flush=True)

if __name__ == '__main__':
    main()
