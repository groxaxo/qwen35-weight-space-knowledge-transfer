#!/usr/bin/env python3
"""Save the selected student as a standard checkpoint and verify every tensor.

Only the student's pre-existing gate/up/down parameters are edited. No teacher,
runtime hook, retrieval table, or reference prompt is included in the model.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
from common import ROOT, announce, atomic_json, digest, load_npz, read_json
from fit_memories import memory_hash
from runtime import Runtime

def find_spec(selection):
    for key in ('selected','winner','selected_candidate'):
        value=selection.get(key)
        if isinstance(value,dict) and 'artifact' in value:return value
    value=selection.get('arms',{}).get('selected')
    if isinstance(value,dict) and 'artifact' in value:return value
    raise KeyError('Selection does not contain a selected memory spec')

def export():
    import torch
    from safetensors import safe_open
    config=read_json(ROOT/'experiment.json')
    selection=read_json(ROOT/'runs'/'selection.json')
    selected=find_spec(selection)
    if not (selection.get('eligible',selection.get('selected_eligible',False))):
        raise RuntimeError('No validation-eligible model to export')
    artifact=ROOT/selected['artifact']
    if digest(artifact)!=selected['artifact_sha256']:
        raise RuntimeError('Selected artifact differs from frozen selection')
    memory=load_npz(artifact)
    if memory_hash(memory)!=selected['memory_sha256']:
        raise RuntimeError('Selected weight values fail identity check')
    output=ROOT/'exports'/'qwen35_08b_revised_transfer'
    receipt_path=ROOT/'runs'/'export.json'
    if receipt_path.exists():
        old=read_json(receipt_path)
        if not old.get('complete') or old.get('selection_sha256')!=digest(ROOT/'runs'/'selection.json'):
            raise RuntimeError('Prior export is incomplete or belongs to another selection')
        for name,info in old['files'].items():
            if digest(output/name)!=info['sha256']:raise RuntimeError('Export bytes changed')
        announce(stage='export_verified_existing',path=str(output));return old
    if output.exists() and any(output.iterdir()):
        raise RuntimeError('Unverified existing export directory; inspect before retry')
    output.mkdir(parents=True,exist_ok=True)
    rt=Runtime(config['student_path'],layers=(int(selected['layer']),))
    started=time.monotonic()
    try:
        applied=rt.apply_memory(int(selected['layer']),memory)
        expected_hashes=selection['arms']['selected']['actual_weight_sha256']
        actual_hashes={str(L):rt.weight_hashes(L) for L in selection['modified_layers']}
        if actual_hashes!=expected_hashes:
            raise RuntimeError('Export applied weights differ from frozen actual BF16 tensors')
        state=rt.model.state_dict()
        identities={}
        for name,tensor in state.items():
            key=(tensor.untyped_storage().data_ptr(),tensor.storage_offset(),tuple(tensor.shape),str(tensor.dtype))
            identities.setdefault(key,[]).append(name)
        aliases={name:group for group in identities.values() for name in group}
        rt.model.save_pretrained(output,safe_serialization=True,max_shard_size='2GB',
                                 save_original_format=False)
        rt.tokenizer.save_pretrained(output)
        serialized={}
        for path in sorted(output.glob('*.safetensors')):
            with safe_open(path,framework='pt',device='cpu') as f:
                for name in f.keys():
                    if name in serialized:raise RuntimeError('Duplicate serialized tensor')
                    if name not in state:raise RuntimeError(f'Unexpected serialized tensor: {name}')
                    tensor=f.get_tensor(name)
                    expected=state[name].detach().cpu()
                    if tensor.shape!=expected.shape or tensor.dtype!=expected.dtype or not torch.equal(tensor,expected):
                        raise RuntimeError(f'Export tensor mismatch: {name}')
                    serialized[name]={'shape':list(tensor.shape),'dtype':str(tensor.dtype),
                                      'file':path.name}
        missing=[]
        for name in state:
            if name not in serialized and not any(alias in serialized for alias in aliases[name]):
                missing.append(name)
        if missing:raise RuntimeError(f'Missing non-tied checkpoint tensors: {missing}')
        files={path.name:{'bytes':path.stat().st_size,'sha256':digest(path)}
               for path in sorted(output.iterdir()) if path.is_file()}
        result={'complete':True,'path':str(output),'selection_sha256':digest(ROOT/'runs'/'selection.json'),
                'selected_memory_sha256':selected['memory_sha256'],
                'base_model_revision':config['student_revision'],
                'parameter_count':sum(p.numel() for p in rt.model.parameters()),
                'state_dict_tensors':len(state),'serialized_tensors':len(serialized),
                'all_tensors_exact':True,'tied_aliases_verified':True,
                'save_original_format':False,'applied':applied,'files':files,
                'total_bytes':sum(f['bytes'] for f in files.values()),
                'runtime':rt.metadata,'seconds':time.monotonic()-started,
                'status':'experimental; final held-out results and replay determine promotion',
                'inference_requires_teacher':False,'inference_requires_hooks':False,
                'inference_requires_reference_context':False}
        atomic_json(output/'experiment_manifest.json',result)
        atomic_json(receipt_path,result)
        announce(stage='export_complete',path=str(output),all_tensors_exact=True,
                 tensors=len(serialized),bytes=result['total_bytes'])
        return result
    finally:
        rt.close()

if __name__=='__main__':export()
