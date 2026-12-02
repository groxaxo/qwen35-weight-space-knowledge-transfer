#!/usr/bin/env python3
"""Live, one-role causal/runtime smoke check; does not edit model weights.

Run teacher and student in separate processes under the service-window wrapper.
Only the first TRAINING fact is read. Replacing the last block's final prompt
state by the supported state must reproduce the supported first-token logits.
This verifies the causal hook site, chat positions, and actual Qwen generation
path; it is not a knowledge-transfer result or a held-out evaluation.
"""
from __future__ import annotations

import argparse
import time
import numpy as np

from common import ROOT, announce, atomic_json, digest, jsonl, read_json, source_contract
from runtime import Runtime


def hook_inventory(model):
    return {name: (len(module._forward_hooks), len(module._forward_pre_hooks))
            for name, module in model.named_modules()}


def run(role):
    output = ROOT/'runs'/f'smoke_{role}.json'
    if output.exists():
        raise FileExistsError(output)
    config = read_json(ROOT/'experiment.json')
    layer = max(config[role+'_layers'])
    record = jsonl(ROOT/'data'/'edit_train.jsonl')[0]
    variant = record['variants'][0]
    runtime = Runtime(config[role+'_path'], layers=(layer,))
    started = time.monotonic()
    try:
        before_hooks = hook_inventory(runtime.model)
        before_weights = runtime.weight_hashes(layer)
        bare = runtime.generate(record, variant, capture=True, max_new_tokens=1, return_logits=True)
        supported = runtime.generate(record, variant, supported=True, capture=True,
                                     max_new_tokens=1, return_logits=True)
        swapped = runtime.generate(record, variant, max_new_tokens=1, return_logits=True,
                                    intervention={'layer': layer, 'position': 'final',
                                                  'mode': 'replace', 'value': supported['states'][f'h{layer}']})
        noop = runtime.generate(record, variant, max_new_tokens=1, return_logits=True,
                                 intervention={'layer': layer, 'position': 'final',
                                               'mode': 'add', 'value': np.zeros_like(bare['states'][f'h{layer}'])})
        differences = {
            'replacement_supported_max_abs_logits': float(np.max(np.abs(swapped['first_token_logits'] - supported['first_token_logits']))),
            'noop_bare_max_abs_logits': float(np.max(np.abs(noop['first_token_logits'] - bare['first_token_logits']))),
        }
        checks = {
            'tested_last_decoder_block': layer == len(runtime.blocks)-1,
            'exact_supported_first_token_logits': bool(np.array_equal(swapped['first_token_logits'], supported['first_token_logits'])),
            'exact_supported_first_token_text': swapped['prediction'] == supported['prediction'],
            'exact_noop_logits': bool(np.array_equal(noop['first_token_logits'], bare['first_token_logits'])),
            'exact_noop_text': noop['prediction'] == bare['prediction'],
            'hooks_restored': hook_inventory(runtime.model) == before_hooks,
            'weights_unchanged': runtime.weight_hashes(layer) == before_weights,
            'subject_precedes_final_prompt': bare['query_subject_token'] < bare['final_prompt_token'],
            'finite_captures': all(np.isfinite(value).all() for run in (bare, supported) for value in run['states'].values()),
            'correct_key_dimensions': bare['states'][f'x{layer}'].shape == bare['states'][f'h{layer}'].shape,
        }
        receipt = {
            'complete': True, 'passed': all(checks.values()), 'role': role,
            'checks': checks, 'differences': differences,
            'record_id': record['id'], 'variant': variant['id'],
            'one_token_only': True, 'knowledge_gain_claimed': False,
            'held_out_data_read': False, 'model_weights_edited': False,
            'first_token_text': {name: result['prediction'] for name, result in
                                [('bare', bare), ('supported', supported), ('swapped', swapped), ('noop', noop)]},
            'source_contract': source_contract(), 'smoke_source_sha256': digest(__file__),
            'runtime': runtime.metadata, 'seconds': time.monotonic()-started,
        }
        atomic_json(output, receipt)
        announce(stage='smoke', role=role, passed=receipt['passed'], checks=checks, differences=differences)
        if not receipt['passed']:
            raise RuntimeError('Live causal runtime smoke checks failed; inspect receipt')
    finally:
        runtime.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=('teacher', 'student'))
    run(parser.parse_args().role)
