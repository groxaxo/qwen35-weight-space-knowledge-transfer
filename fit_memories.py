#!/usr/bin/env python3
"""Compile functionally checked targets; no validation/test prompts are read."""
from __future__ import annotations
import argparse
import hashlib
import json
import numpy as np
from common import (ROOT, announce, atomic_json, atomic_npz, canonical_hash,
                    digest, load_npz, read_json)
from keyed_memory import compile_keyed_memory, bf16_round

FIELDS=('units','gate_rows','up_rows','down_columns')

def verify_oracle_inputs(config):
    from oracle_stage import _inputs, _contract
    selection=_inputs(config)
    oracle=read_json(ROOT/'runs'/'oracle_results.json')
    if not oracle.get('complete') or oracle['contract']['inputs']!=_contract(selection):
        raise RuntimeError('Oracle source and data contract is incomplete or changed')
    if oracle['contract']['maps_sha256']!=digest(ROOT/'runs'/'plato_maps.json'):
        raise RuntimeError('Oracle alignment maps changed')
    for name,expected in oracle['artifact_sha256'].items():
        if digest(ROOT/name)!=expected:raise RuntimeError(f'Oracle artifact changed: {name}')
    return oracle

def memory_hash(memory):
    h=hashlib.sha256()
    for key in FIELDS:
        a=np.ascontiguousarray(memory[key])
        h.update(key.encode());h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()

def target_key(config):
    return config.get('target_key',config['mode']+'_L'+str(config['layer']))

def generic_anchor_bank(layer):
    """Verify the fixed raw-text fitting bank without opening held-out data."""
    artifact='runs/generic_fit_anchors.npz'
    receipt_path='runs/generic_fit_anchors.json'
    dataset='data/generic_fit.jsonl'
    receipt=read_json(ROOT/receipt_path)
    manifest=read_json(ROOT/'data/generic_fit_manifest.json')
    protocol=read_json(ROOT/'refinement_protocol.json')
    config=read_json(ROOT/'experiment.json')
    if (not receipt.get('complete') or int(receipt.get('layer',-1))!=int(layer)
            or receipt.get('artifact')!=artifact or receipt.get('dataset')!=dataset
            or receipt.get('model_weights_unchanged') is not True
            or receipt.get('parameters_unchanged') is not True
            or receipt.get('hooks_removed') is not True
            or receipt.get('artifact_sha256')!=digest(ROOT/artifact)
            or receipt.get('dataset_sha256')!=digest(ROOT/dataset)
            or not manifest.get('complete') or manifest.get('file')!=dataset
            or manifest.get('sha256')!=digest(ROOT/dataset)
            or manifest.get('protocol_sha256')!=digest(ROOT/'refinement_protocol.json')):
        raise RuntimeError('Raw-language preservation anchors failed provenance checks')
    contract=receipt['input_contract']
    if (contract.get('model_path')!=config['student_path']
            or contract.get('model_revision')!=config['student_revision']
            or contract.get('data',{}).get('protocol_sha256')!=digest(ROOT/'refinement_protocol.json')):
        raise RuntimeError('Raw-language anchors came from a different model or protocol')
    for name,expected in contract['code_sha256'].items():
        if digest(ROOT/name)!=expected:raise RuntimeError(f'Anchor capture source changed: {name}')
    X=load_npz(ROOT/artifact)['X']
    if (X.ndim!=2 or min(X.shape)<1 or X.dtype!=np.float32 or not np.isfinite(X).all()
            or int(receipt.get('rows',-1))!=len(X)
            or len(X)>int(protocol['generic_fit_max_rows'])):
        raise RuntimeError('Raw-language preservation anchor matrix is invalid')
    return X, {'artifact':artifact,'artifact_sha256':digest(ROOT/artifact),
               'receipt':receipt_path,'receipt_sha256':digest(ROOT/receipt_path),
               'dataset':dataset,'dataset_sha256':digest(ROOT/dataset),
               'rows':len(X)}

def anchor_inputs(spec, arrays):
    """Keep existing guard weight intact while adding a second weighted family."""
    L=int(spec['layer']); old=arrays[f'anchors_X_L{L}']
    policy=spec.get('anchor_policy','existing')
    original_weight=float(spec['locality_weight'])
    if policy=='existing':
        return old,None,{'policy':policy,'families':[
            {'name':'existing','rows':len(old),'total_weight':original_weight}]}
    if policy!='augmented':raise ValueError(f'Unknown anchor policy: {policy}')
    protocol=read_json(ROOT/'refinement_protocol.json')
    if (protocol.get('registered_before_v3_generation') is not True
            or int(protocol['write_layer'])!=L
            or original_weight!=float(protocol['locality_weight'])):
        raise RuntimeError('Augmented anchor specification differs from registered protocol')
    raw,provenance=generic_anchor_bank(L)
    if raw.shape[1]!=old.shape[1]:raise RuntimeError('Anchor family hidden widths differ')
    raw_weight=float(protocol['raw_language_weight'])
    if not np.isfinite(raw_weight) or raw_weight<=0:
        raise ValueError('Raw-language family weight must be positive')
    combined=np.concatenate([old,raw])
    row_weights=np.concatenate([np.full(len(old),original_weight/len(old),np.float64),
                                np.full(len(raw),raw_weight/len(raw),np.float64)])
    return combined,row_weights,{'policy':policy,'families':[
        {'name':'existing','rows':len(old),'total_weight':original_weight},
        {'name':'raw_language','rows':len(raw),'total_weight':raw_weight}],
        'generic_bank':provenance,'protocol_sha256':digest(ROOT/'refinement_protocol.json')}

def compile_one(spec, targets, config, out_name, control=None):
    L=int(spec['layer'])
    arrays=load_npz(ROOT/'runs'/'oracle_targets.npz')
    weights=load_npz(ROOT/'runs'/f'base_mlp_L{L}.npz')
    oracle=read_json(ROOT/'runs'/'oracle_results.json')
    ids=[row.get('group_id',row['id']) for row in oracle['rows']]
    anchors,row_weights,anchor_provenance=anchor_inputs(spec,arrays)
    memory=compile_keyed_memory(arrays[f'X_L{L}'], targets, ids,
        anchors,weights['gate'],weights['up'],weights['down'],
        key_ridge=float(spec['key_ridge']),locality_weight=float(spec['locality_weight']),
        alpha=float(config['gate_alpha']),units_per_fact=int(config['units_per_fact']),
        quantize=bf16_round,anchor_row_weights=row_weights)
    out=ROOT/'runs'/'memories';out.mkdir(exist_ok=True)
    path=out/(out_name+'.npz')
    metadata=dict(spec,artifact=str(path.relative_to(ROOT)),memory_sha256=memory_hash(memory),
                  diagnostics=memory['metadata'],control=control,
                  anchor_fit_provenance=anchor_provenance,
                  compiler_sha256=digest(ROOT/'keyed_memory.py'),
                  targets_sha256=digest(ROOT/'runs'/'oracle_targets.npz'))
    if path.exists():
        existing=load_npz(path)
        if memory_hash(existing)!=metadata['memory_sha256']:
            raise RuntimeError(f'Refusing to overwrite different compiled memory {path}')
    else:
        atomic_npz(path,**{k:memory[k] for k in FIELDS})
    metadata['artifact_sha256']=digest(path)
    atomic_json(out/(out_name+'.json'),metadata)
    return metadata

def fit_all():
    config=read_json(ROOT/'experiment.json')
    oracle=verify_oracle_inputs(config)
    watched=['fit_memories.py','keyed_memory.py','experiment.json','runs/oracle_results.json']
    starting_hashes={name:digest(ROOT/name) for name in watched}
    arrays=load_npz(ROOT/'runs'/'oracle_targets.npz')
    candidates=[]
    for chosen in oracle['selected_write_configs']:
        key=target_key(chosen)
        D=arrays[key]*float(chosen['dose'])
        for kr in config['key_ridges']:
            for lw in config['locality_weights']:
                name=f"{chosen['mode']}_L{chosen['layer']}_d{chosen['dose']:g}_r{kr:g}_w{lw:g}"
                spec=dict(chosen,id=name,target_key=key,key_ridge=kr,locality_weight=lw)
                result=compile_one(spec,D,config,name)
                candidates.append(result)
                announce(stage='fit',candidate=name,relative_error=result['diagnostics']['train_relative_error'],
                         anchor_rmse=result['diagnostics']['anchor_shift_rmse'],units=result['diagnostics']['units_written'])
    if not candidates:
        raise RuntimeError('No causal activation improvement to compile')
    verify_oracle_inputs(config)
    if starting_hashes!={name:digest(ROOT/name) for name in watched}:
        raise RuntimeError('Compiler or source changed during fitting')
    result={'complete':True,'oracle_sha256':digest(ROOT/'runs'/'oracle_results.json'),
            'targets_sha256':digest(ROOT/'runs'/'oracle_targets.npz'),
            'config_sha256':digest(ROOT/'experiment.json'),'candidates':candidates,
            'unique_memory_hashes':len(set(c['memory_sha256'] for c in candidates)),
            'compiler_source_hashes':starting_hashes}
    atomic_json(ROOT/'runs'/'candidates.json',result)
    announce(stage='fit_complete',candidates=len(candidates),unique=result['unique_memory_hashes'])

def shuffled_control(spec):
    """Derange fact-associated values, keeping exactly the same keys and units."""
    config=read_json(ROOT/'experiment.json')
    oracle=verify_oracle_inputs(config)
    arrays=load_npz(ROOT/'runs'/'oracle_targets.npz')
    D=arrays[spec['target_key']]*float(spec['dose'])
    group_ids=[r.get('group_id',r['id']) for r in oracle['rows']]
    groups=list(dict.fromkeys(group_ids))
    if len(groups)<2:raise RuntimeError('A shuffled control requires multiple facts')
    train={r['id']:r for r in __import__('common').jsonl(ROOT/'data'/'edit_train.jsonl')}
    labels=[set(train[g]['answers']) for g in groups]
    rng=np.random.default_rng(config['seed'])
    best=None;bad_best=len(groups)+1
    for _ in range(2000):
        perm=rng.permutation(len(groups))
        if np.any(perm==np.arange(len(groups))):continue
        bad=sum(bool(labels[i]&labels[int(j)]) for i,j in enumerate(perm))
        if bad<bad_best:best=perm;bad_best=bad
        if bad==0:break
    if best is None:raise RuntimeError('Could not form a fact derangement')
    shuffled=np.empty_like(D)
    for i,j in enumerate(best):
        dst=np.asarray([k for k,g in enumerate(group_ids) if g==groups[i]])
        src=np.asarray([k for k,g in enumerate(group_ids) if g==groups[int(j)]])
        if len(dst)!=len(src):raise RuntimeError('Unequal fact-group sizes')
        shuffled[dst]=D[src]
    control={'kind':'fact_value_derangement','seed':config['seed'],
             'mapping':{g:groups[int(j)] for g,j in zip(groups,best)},
             'fixed_fact_points':0,'same_answer_groups':bad_best,
             'target_norm_before':float(np.linalg.norm(D)),
             'target_norm_after':float(np.linalg.norm(shuffled)),
             'interpretation':'Tests fact-value association, not unique benefit of teacher hidden states.'}
    name=spec['id']+'__shuffled'
    result=compile_one(dict(spec,id=name,mode='shuffled_control'),shuffled,config,name,control)
    a=load_npz(ROOT/spec['artifact']);b=load_npz(ROOT/result['artifact'])
    if not all(np.array_equal(a[k],b[k]) for k in ('units','gate_rows','up_rows')):
        raise RuntimeError('Shuffled control changed keys or unit locations')
    result['keys_identical_to_selected']=True
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--all',action='store_true');a=p.parse_args()
    fit_all()
