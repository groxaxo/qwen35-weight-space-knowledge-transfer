#!/usr/bin/env python3
"""Compile the prospectively fixed v3 anchor/dose ablation on CPU.

This stage reuses immutable factual captures and causal targets. It never opens
validation questions, generic validation text, or any sealed test data. The two
zero-dose models are unit-replacement diagnostics, not selection candidates.
"""
from __future__ import annotations

import numpy as np

from common import ROOT, announce, atomic_json, digest, load_npz, read_json
from fit_memories import compile_one, generic_anchor_bank, verify_oracle_inputs


def registered_protocol():
    protocol=read_json(ROOT/'refinement_protocol.json')
    expected={'write_layer':23,'mode':'native','target_key':'native_L23',
              'key_ridge':0.01,'locality_weight':10.0,'raw_language_weight':10.0,
              'gate_alpha':5.0,'units_per_fact':1,
              'anchor_policies':['existing','augmented'],
              'doses':[0.5,0.75,1.0,1.3],'diagnostic_doses':[0.0],
              'diagnostics_eligible_for_selection':False}
    if protocol.get('registered_before_v3_generation') is not True:
        raise RuntimeError('Refinement must be registered before generation')
    for name,value in expected.items():
        if protocol.get(name)!=value:
            raise RuntimeError(f'Refinement differs from the fixed design: {name}')
    return protocol


def fit():
    if (ROOT/'runs/test_started.json').exists() or (ROOT/'runs/selection.json').exists():
        raise RuntimeError('Cannot compile a refinement after selection or final-test start')
    protocol=registered_protocol()
    config=read_json(ROOT/'experiment.json')
    if (float(config['gate_alpha'])!=float(protocol['gate_alpha'])
            or int(config['units_per_fact'])!=int(protocol['units_per_fact'])):
        raise RuntimeError('Base compiler configuration differs from refinement')
    oracle=verify_oracle_inputs(config)
    if oracle.get('targets_are_unscaled') is not True:
        raise RuntimeError('The target bank must contain unscaled causal vectors')
    layer=int(protocol['write_layer'])
    references=[c for c in oracle['selected_write_configs']
                if int(c['layer'])==layer and c['mode']=='native']
    if not references or max(c['training_correct'] for c in references)<=oracle['baseline_training_correct']:
        raise RuntimeError('Refinement layer lacks a causally effective native target')
    generic_anchor_bank(layer)
    watched=['fit_refinement.py','fit_memories.py','keyed_memory.py','experiment.json',
             'refinement_protocol.json','runs/refinement_origin.json',
             'capture_generic_anchors.py','data/generic_fit.jsonl',
             'data/generic_fit_manifest.json','runs/generic_fit_anchors.json',
             'runs/generic_fit_anchors.npz','runs/oracle_results.json',
             'runs/oracle_targets.npz',f'runs/base_mlp_L{layer}.npz']
    starting={name:digest(ROOT/name) for name in watched}
    arrays=load_npz(ROOT/'runs/oracle_targets.npz')
    native=arrays[protocol['target_key']]
    if not np.isfinite(native).all():raise RuntimeError('Nonfinite native factual targets')
    candidates=[]
    for policy in protocol['anchor_policies']:
        # Diagnostics come first so their preservation loss can be inspected
        # without confusing their zero requested shift with an unchanged model.
        for dose in [*protocol['diagnostic_doses'],*protocol['doses']]:
            diagnostic=dose in protocol['diagnostic_doses']
            ident=f"native_L{layer}_{policy}_d{dose:g}_r{protocol['key_ridge']:g}_w{protocol['locality_weight']:g}"
            spec={'id':ident,'mode':'native','layer':layer,'dose':float(dose),
                  'target_key':protocol['target_key'],'anchor_policy':policy,
                  'key_ridge':float(protocol['key_ridge']),
                  'locality_weight':float(protocol['locality_weight']),
                  'raw_language_weight':float(protocol['raw_language_weight']) if policy=='augmented' else 0.0,
                  'diagnostic_only':diagnostic,
                  'refinement_protocol_sha256':starting['refinement_protocol.json'],
                  'causal_reference':references[0]}
            # Scale the desired residual addition before solving. The removed
            # original contribution is still restored at its full strength.
            result=compile_one(spec,native*float(dose),config,ident)
            candidates.append(result)
            announce(stage='refinement_fit',candidate=ident,diagnostic_only=diagnostic,
                     train_relative_error=result['diagnostics']['train_relative_error'],
                     train_rmse=result['diagnostics']['train_rmse'],
                     anchor_rmse=result['diagnostics']['anchor_shift_rmse'],
                     anchor_total_weight=result['diagnostics']['anchor_total_weight'],
                     units=result['diagnostics']['units_written'])
    verify_oracle_inputs(config)
    generic_anchor_bank(layer)
    if starting!={name:digest(ROOT/name) for name in watched}:
        raise RuntimeError('Refinement inputs changed while fitting')
    result={'schema_version':3,'complete':True,'candidates':candidates,
            'selection_candidate_count':sum(not c['diagnostic_only'] for c in candidates),
            'diagnostic_candidate_count':sum(c['diagnostic_only'] for c in candidates),
            'unique_memory_hashes':len({c['memory_sha256'] for c in candidates}),
            'oracle_sha256':starting['runs/oracle_results.json'],
            'targets_sha256':starting['runs/oracle_targets.npz'],
            'config_sha256':starting['experiment.json'],
            'compiler_source_hashes':starting,
            'protocol':protocol,
            'scope':'Fixed dose-by-anchor ablation after failed v2 development preservation; final test remains sealed.'}
    atomic_json(ROOT/'runs/candidates.json',result)
    announce(stage='refinement_fit_complete',candidates=len(candidates),
             selectable=result['selection_candidate_count'],
             diagnostics=result['diagnostic_candidate_count'])
    return result


if __name__=='__main__':
    fit()
