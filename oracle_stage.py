#!/usr/bin/env python3
"""Training-only causal gates for native WSP and affine Plato targets.

--fit-maps performs CPU-only calibration; --run loads only the student. This
module never reads validation or sealed evaluation files. Arrays exported for
the compiler are UNscaled; selected configuration doses are applied later.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import time

import numpy as np

from aligned_key import fit_state_map, map_state
from common import (ROOT, CaptureCache, announce, atomic_json, atomic_npz,
                    canonical_hash, digest, jsonl, load_npz, read_json,
                    source_contract, variants)
from runtime import Runtime
from scoring import score_answer

CALIBRATION_FINAL_ANCHORS = 128
LOCALITY_FINAL_ANCHORS = 64
MAX_NONFINAL_ANCHORS = 4096


def _inputs(config):
    selection = read_json(ROOT/'runs'/'training_selection.json')
    student = read_json(ROOT/'runs'/'student_capture.json')
    teacher = read_json(ROOT/'runs'/'teacher_capture.json')
    contract = source_contract()
    for name, value in [('selection', selection), ('student', student), ('teacher', teacher)]:
        if not value.get('complete') or value.get('source_contract') != contract:
            raise RuntimeError(f'{name} capture is incomplete or stale')
    if student['selection_sha256'] != digest(ROOT/'runs'/'training_selection.json'):
        raise RuntimeError('Student capture selection hash differs')
    cal_ids = selection['calibration_ids']
    if len(cal_ids) != len(set(cal_ids)) or len(cal_ids) < max(257, config['minimum_calibration_facts']):
        raise RuntimeError('At least 257 distinct joint-correct calibration facts required')
    if len(selection['edit_ids']) != len(set(selection['edit_ids'])):
        raise RuntimeError('Duplicate selected edit facts')
    if len(selection['edit_ids']) < config['minimum_edit_facts']:
        raise RuntimeError('Too few selected edit facts')
    return selection


def _contract(selection):
    names = ['experiment.json', 'common.py', 'runtime.py', 'scoring.py',
             'capture.py', 'aligned_key.py', 'oracle_stage.py',
             'runs/training_selection.json', 'runs/student_capture.json',
             'runs/teacher_capture.json', 'data/calibration.jsonl',
             'data/edit_train.jsonl', 'data/locality_anchors.jsonl',
             'data/same_subject_controls.jsonl']
    return {'files': {name: digest(ROOT/name) for name in names},
            'calibration_ids': selection['calibration_ids'],
            'edit_ids': selection['edit_ids'],
            'anchor_policy': {'calibration_final': CALIBRATION_FINAL_ANCHORS,
                              'locality_final': LOCALITY_FINAL_ANCHORS,
                              'maximum_nonfinal': MAX_NONFINAL_ANCHORS}}


def _capture(cache, record, variant, provenance, supported=False):
    value = cache.get(record, variant, supported=supported)
    path, state_path = cache.paths(record, variant, supported)
    provenance[str(path.relative_to(ROOT))] = digest(path)
    provenance[str(state_path.relative_to(ROOT))] = digest(state_path)
    return value


def fit_maps(config):
    selection = _inputs(config)
    contract = _contract(selection)
    index_path = ROOT/'runs'/'plato_maps.json'
    if index_path.exists():
        return _load_maps(config, selection)[0]
    teacher, student = CaptureCache('teacher', config), CaptureCache('student', config)
    records = {r['id']: r for r in jsonl(ROOT/'data'/'calibration.jsonl')}
    paired = []
    provenance = {}
    for identifier in selection['calibration_ids']:
        record = records[identifier]
        variant = variants(record)[0]
        t = _capture(teacher, record, variant, provenance)
        s = _capture(student, record, variant, provenance)
        if not t['correct'] or not s['correct']:
            raise RuntimeError('A calibration fact is not jointly correct')
        paired.append((t['states'], s['states']))
    entries = []
    for tl, sl in config['plato_pairs']:
        key = f't{tl}_s{sl}'
        target = ROOT/'runs'/'maps'/f'{key}.npz'
        T = np.stack([t[f'hs{tl}'] for t, s in paired])
        S = np.stack([s[f'hs{sl}'] for t, s in paired])
        fit = fit_state_map(T, S, rank=config['calibration_rank'])
        atomic_npz(target, **{name: np.asarray(fit[name])
                            for name in ['mu_t', 'mu_s', 'P_t', 'P_s', 'R', 'scale']})
        entry = {'key': key, 'teacher_layer': int(tl), 'student_layer': int(sl),
                 'path': str(target.relative_to(ROOT)), 'sha256': digest(target),
                 'metadata': fit['metadata']}
        atomic_json(target.with_suffix('.json'), {'complete': True, 'contract': contract, **entry})
        entries.append(entry)
        announce(stage='plato_map_fit', pair=key, **fit['metadata'])
    if _contract(selection) != contract:
        raise RuntimeError('Oracle source changed while maps were fitting')
    result = {'complete': True, 'contract': contract, 'joint_calibration_facts': len(paired),
              'maps': entries, 'capture_provenance': provenance}
    atomic_json(index_path, result)
    return result


def _load_maps(config, selection):
    path = ROOT/'runs'/'plato_maps.json'
    value = read_json(path)
    if not value.get('complete') or value.get('contract') != _contract(selection):
        raise RuntimeError('Affine-map receipt is incomplete or stale')
    expected = {(int(t), int(s)) for t, s in config['plato_pairs']}
    if {(e['teacher_layer'], e['student_layer']) for e in value['maps']} != expected:
        raise RuntimeError('Affine-map layer pairs differ from configuration')
    for name, expected_hash in value.get('capture_provenance', {}).items():
        if digest(ROOT/name) != expected_hash:
            raise RuntimeError(f'Changed map calibration capture: {name}')
    fits = {}
    for entry in value['maps']:
        filename = ROOT/entry['path']
        if digest(filename) != entry['sha256']:
            raise RuntimeError('Affine-map array hash failed')
        fit = load_npz(filename)
        fit['scale'] = float(fit['scale'])
        fits[entry['key']] = fit
    return value, fits


class OracleCache:
    """Generation/forward cache with complete source and intervention identity."""
    def __init__(self, contract, config):
        self.contract, self.config = contract, config
        self.root = ROOT/'runs'/'oracle_cache'
        self.root.mkdir(parents=True, exist_ok=True)
        self.calls = 0
        self.hits = 0

    def _paths(self, identity):
        name = canonical_hash(identity)
        return self.root/(name+'.json'), self.root/(name+'.npz')

    def _read(self, path, state_path, identity, capture):
        if not path.exists():
            return None
        value = read_json(path)
        if not value.get('complete') or value.get('contract') != identity:
            raise RuntimeError(f'Stale/incomplete oracle cache: {path}')
        result = value['result'].copy()
        if capture:
            if not state_path.exists() or digest(state_path) != value['states_sha256']:
                raise RuntimeError(f'Corrupt oracle state cache: {state_path}')
            result['states'] = load_npz(state_path)
        self.hits += 1
        return result

    def _write(self, path, state_path, identity, result, states):
        value = {'complete': True, 'contract': identity, 'result': result}
        if states is not None:
            if not all(np.isfinite(a).all() for a in states.values()):
                raise RuntimeError('Nonfinite oracle capture')
            atomic_npz(state_path, **states)
            value['states_sha256'] = digest(state_path)
        atomic_json(path, value)
        self.calls += 1

    def get(self, runtime, record, variant, intervention, *, capture=False, tag):
        vector = np.ascontiguousarray(intervention['value'], dtype=np.float32)
        detail = {k: v for k, v in intervention.items() if k != 'value'}
        detail.update(value_sha256=hashlib.sha256(vector.tobytes()).hexdigest(),
                      value_shape=list(vector.shape), value_dtype='float32')
        identity = {'base': self.contract, 'operation': 'generate', 'tag': tag,
                    'record_sha256': canonical_hash(record), 'variant': variant['id'],
                    'intervention': detail, 'capture_hidden_states': bool(capture),
                    'max_new_tokens': self.config['generation_max_new_tokens']}
        path, state_path = self._paths(identity)
        cached = self._read(path, state_path, identity, capture)
        if cached is not None:
            return cached
        if runtime is None:
            raise FileNotFoundError(path)
        result = runtime.generate(record, variant, supported=False, capture=capture,
                                  intervention=dict(intervention, value=vector),
                                  max_new_tokens=self.config['generation_max_new_tokens'])
        states = result.pop('states', None)
        if capture:
            if states is None:
                raise RuntimeError('Missing oracle hidden states')
            states = {k: v for k, v in states.items() if k.startswith('h')}
        elif states is not None:
            raise RuntimeError('Unexpected uncached oracle states')
        item = variant['completion']
        result['score'] = score_answer(result['prediction'], item['answers'], item.get('competitors'))
        if bool(result['correct']) != bool(result['score']['correct']):
            raise RuntimeError('Runtime and frozen scorer disagree')
        self._write(path, state_path, identity, result, states)
        if states is not None:
            result['states'] = states
        return result

    def full_nonfinal(self, runtime, record, variant, layers):
        identity = {'base': self.contract, 'operation': 'full_nonfinal_mlp_inputs',
                    'record_sha256': canonical_hash(record), 'variant': variant['id'],
                    'layers': list(layers), 'exclusion': 'final_prompt_token_only'}
        path, state_path = self._paths(identity)
        cached = self._read(path, state_path, identity, True)
        if cached is not None:
            return cached
        states, handles = {}, []
        try:
            for layer in layers:
                def hook(_module, args, layer=layer):
                    if f'nonfinal_x{layer}' in states:
                        raise RuntimeError('Full-anchor prefill unexpectedly ran twice')
                    tensor = args[0]
                    if tensor.ndim != 3 or tensor.shape[0] != 1:
                        raise RuntimeError('Unexpected full-anchor MLP input')
                    states[f'nonfinal_x{layer}'] = tensor[0, :-1].detach().float().cpu().numpy().copy()
                handles.append(runtime.blocks[layer].mlp.register_forward_pre_hook(hook))
            result = runtime.capture_only(record, variant, supported=False)
        finally:
            for handle in reversed(handles):
                handle.remove()
        result.pop('states', None)
        if set(states) != {f'nonfinal_x{layer}' for layer in layers}:
            raise RuntimeError('Incomplete full-anchor capture')
        for value in states.values():
            if len(value) != result['input_tokens'] - 1:
                raise RuntimeError('Full-anchor token count differs from prompt')
        result['nonfinal_tokens'] = int(result['input_tokens'] - 1)
        self._write(path, state_path, identity, result, states)
        result['states'] = states
        return result


def _dose_tag(dose):
    # Configuration currently has 1.0/1.3; retain exact dose in every receipt.
    return 'd' + str(round(float(dose) * 10)).zfill(2)


def choose_write_configs(config, native, hybrid, hybrid_changed, baseline, total):
    """At most two distinct write layers, best dose and native control at each.

    Dose ties favor the lower dose. Layer ties favor the earlier layer. This
    reserves the bounded compiler budget for site coverage instead of letting
    two perfect-training doses at one site consume both candidate slots.
    """
    candidates = []
    for layer in config['write_layers']:
        pairs = [(int(layer), float(dose)) for dose in config['oracle_doses']]
        pairs.sort(key=lambda p: (-max(native[p], hybrid[p]), p[1]))
        best = pairs[0]
        if max(native[best], hybrid[best]) > baseline:
            candidates.append(best)
    candidates.sort(key=lambda p: (-max(native[p], hybrid[p]), p[0], p[1]))
    chosen = candidates[:min(2, config.get('maximum_write_layers', 2))]
    result = []
    for layer, dose in chosen:
        result.append({'layer': layer, 'dose': dose, 'mode': 'native',
                       'target_key': f'native_L{layer}',
                       'training_correct': int(native[(layer, dose)]), 'total': total})
        if hybrid_changed[(layer, dose)]:
            if hybrid[(layer, dose)] <= native[(layer, dose)]:
                raise RuntimeError('Changed hybrid targets must strictly improve native oracle')
            result.append({'layer': layer, 'dose': dose, 'mode': 'hybrid',
                           'target_key': f'hybrid_L{layer}_{_dose_tag(dose)}',
                           'training_correct': int(hybrid[(layer, dose)]), 'total': total})
    return result


def _plain(result):
    return {k: v for k, v in result.items() if k != 'states'}


def _base_matrices(runtime, layers, contract):
    result = {}
    snapshots = runtime.snapshot_weights(layers)
    for layer in layers:
        path = ROOT/'runs'/f'base_mlp_L{layer}.npz'
        receipt_path = path.with_suffix('.json')
        hashes = runtime.weight_hashes(layer)
        if receipt_path.exists():
            receipt = read_json(receipt_path)
            if (not receipt.get('complete') or receipt['contract'] != contract
                    or receipt['weight_sha256'] != hashes or digest(path) != receipt['sha256']):
                raise RuntimeError('Base MLP artifact is stale or corrupt')
        else:
            matrices = snapshots[layer]
            atomic_npz(path, gate=matrices['gate_proj'].float().numpy(),
                       up=matrices['up_proj'].float().numpy(),
                       down=matrices['down_proj'].float().numpy())
            receipt = {'complete': True, 'contract': contract,
                       'path': str(path.relative_to(ROOT)), 'sha256': digest(path),
                       'weight_sha256': hashes, 'storage': 'float32 representation of base BF16'}
            atomic_json(receipt_path, receipt)
        result[str(layer)] = receipt
    return result


def run_oracles(config):
    selection = _inputs(config)
    maps_index, fits = _load_maps(config, selection)
    contract = _contract(selection)
    teacher, student = CaptureCache('teacher', config), CaptureCache('student', config)
    records_by_id = {r['id']: r for r in jsonl(ROOT/'data'/'edit_train.jsonl')}
    records = [records_by_id[x] for x in selection['edit_ids']]
    layers = [int(x) for x in config['write_layers']]
    doses = [float(x) for x in config['oracle_doses']]
    if len({_dose_tag(x) for x in doses}) != len(doses):
        raise RuntimeError('Dose tags would collide')
    rows, provenance, bare, supported, teacher_bare = [], {}, {}, {}, {}
    groups = selection['edit_ids']
    for record in records:
        if len(variants(record)) != 4:
            raise RuntimeError('Four training phrasings are required')
        for variant in variants(record):
            key = (record['id'], variant['id'])
            rows.append({'id': record['id'], 'variant': variant['id'], 'group_id': record['id']})
            bare[key] = _capture(student, record, variant, provenance)
            supported[key] = _capture(student, record, variant, provenance, supported=True)
            if not supported[key]['correct']:
                raise RuntimeError('Selected fact is not supported-correct on every training phrase')
            if variant['id'] in config['eligibility_variants']:
                teacher_bare[key] = _capture(teacher, record, variant, provenance)
                if not teacher_bare[key]['correct'] or bare[key]['correct']:
                    raise RuntimeError('Selected training gap eligibility failed')
    row_keys = [(r['id'], r['variant']) for r in rows]
    row_index = {k: i for i, k in enumerate(row_keys)}
    baseline = sum(int(bare[key]['correct']) for key in row_keys)
    total = len(rows)
    native_vectors = {}
    for layer in layers:
        for record in records:
            differences = [supported[(record['id'], v['id'])]['states'][f'h{layer}'].astype(np.float64)
                           - bare[(record['id'], v['id'])]['states'][f'h{layer}'].astype(np.float64)
                           for v in variants(record)]
            native_vectors[(layer, record['id'])] = np.mean(differences, axis=0).astype(np.float32)

    # Final-token guard rows and already captured sampled nonfinal rows.
    final_anchor_states, sampled_nonfinal_states, anchor_sources = [], [], []
    cal_by_id = {r['id']: r for r in jsonl(ROOT/'data'/'calibration.jsonl')}
    cal_records = [cal_by_id[x] for x in selection['calibration_ids'][:CALIBRATION_FINAL_ANCHORS]]
    loc_records = jsonl(ROOT/'data'/'locality_anchors.jsonl')[:LOCALITY_FINAL_ANCHORS]
    controls = [r for r in jsonl(ROOT/'data'/'same_subject_controls.jsonl')
                if r.get('edit_fact_id', r['id']) in groups]
    for kind, pool in [('calibration', cal_records), ('locality', loc_records), ('same_subject', controls)]:
        for record in pool:
            for variant in variants(record):
                value = _capture(student, record, variant, provenance)
                final_anchor_states.append(value['states'])
                sampled_nonfinal_states.append(value['states'])
                anchor_sources.append({'kind': kind, 'id': record['id'], 'variant': variant['id'],
                                       'correct': value['correct'], 'prediction': value['prediction']})
    oracle_contract = {'inputs': contract, 'maps_sha256': digest(ROOT/'runs'/'plato_maps.json'),
                       'capture_provenance_sha256': canonical_hash(provenance),
                       'student_revision': config['student_revision']}
    result_path = ROOT/'runs'/'oracle_results.json'
    if result_path.exists():
        old = read_json(result_path)
        if not old.get('complete') or old.get('contract') != oracle_contract:
            raise RuntimeError('Oracle receipt is incomplete or stale')
        for name, value in old['artifact_sha256'].items():
            if digest(ROOT/name) != value:
                raise RuntimeError('Oracle artifact hash failed')
        announce(stage='oracle_complete_cached', baseline=old['baseline_training_correct'],
                 selected=old['selected_write_configs'])
        return old

    cache = OracleCache(oracle_contract, config)
    runtime = Runtime(config['student_path'], layers=config['student_layers'])
    started = time.monotonic()
    try:
        base_artifacts = _base_matrices(runtime, layers, oracle_contract)
        native_results, native_counts, native_fact_counts = [], {}, {}
        for layer in layers:
            for dose in doses:
                count = 0
                for record in records:
                    fact_count = 0
                    for variant in variants(record):
                        result = cache.get(runtime, record, variant,
                                           {'layer': layer, 'position': 'final', 'mode': 'add',
                                            'value': dose*native_vectors[(layer, record['id'])]},
                                           tag=f'native_L{layer}_{_dose_tag(dose)}')
                        correct = int(result['correct'])
                        count += correct
                        fact_count += correct
                        native_results.append({'layer': layer, 'dose': dose, **_plain(result)})
                    native_fact_counts[(layer, dose, record['id'])] = fact_count
                native_counts[(layer, dose)] = count
                announce(stage='native_oracle', layer=layer, dose=dose, correct=count, total=total, baseline=baseline)
                atomic_json(ROOT/'runs'/'oracle_progress.json', {'complete': False, 'stage': 'native_oracles',
                            'layer': layer, 'dose': dose, 'correct': count, 'total': total,
                            'new_calls': cache.calls, 'cache_hits': cache.hits})

        plato_results, plato_vectors, plato_eligible = [], {}, []
        for entry in maps_index['maps']:
            pair = entry['key']
            for record in records:
                predictions, differences = [], {layer: [] for layer in layers}
                for variant in variants(record):
                    if variant['id'] not in config['eligibility_variants']:
                        continue
                    key = (record['id'], variant['id'])
                    target = map_state(teacher_bare[key]['states'][f"hs{entry['teacher_layer']}"], fits[pair])
                    result = cache.get(runtime, record, variant,
                                       {'layer': entry['student_layer'], 'position': 'subject',
                                        'mode': 'replace', 'value': target}, capture=True,
                                       tag=f'plato_direct_{pair}')
                    predictions.append(_plain(result))
                    for layer in layers:
                        differences[layer].append(result['states'][f'h{layer}'].astype(np.float64)
                                                  - bare[key]['states'][f'h{layer}'].astype(np.float64))
                eligible = len(predictions) == 2 and all(p['correct'] for p in predictions)
                plato_results.append({'pair': pair, 'id': record['id'], 'eligible': eligible,
                                      'correct': sum(int(p['correct']) for p in predictions),
                                      'total': len(predictions), 'predictions': predictions})
                if eligible:
                    plato_eligible.append((pair, record['id']))
                    for layer in layers:
                        if layer < entry['student_layer']:
                            continue
                        plato_vectors[(pair, record['id'], layer)] = np.mean(differences[layer], axis=0).astype(np.float32)
            announce(stage='plato_direct', pair=pair,
                     eligible_facts=sum(int(x['eligible']) for x in plato_results if x['pair'] == pair))

        # Only a successful direct Plato swap is allowed to propose a value.
        mean_results, mean_fact_counts = [], {}
        for pair, identifier in plato_eligible:
            record = records_by_id[identifier]
            for layer in layers:
                vector = plato_vectors.get((pair, identifier, layer))
                if vector is None:
                    continue
                for dose in doses:
                    count = 0
                    for variant in variants(record):
                        result = cache.get(runtime, record, variant,
                                           {'layer': layer, 'position': 'final', 'mode': 'add', 'value': dose*vector},
                                           tag=f'plato_mean_{pair}_L{layer}_{_dose_tag(dose)}')
                        count += int(result['correct'])
                        mean_results.append({'pair': pair, 'layer': layer, 'dose': dose, **_plain(result)})
                    mean_fact_counts[(pair, identifier, layer, dose)] = count
                announce(stage='plato_mean', pair=pair, id=identifier, layer=layer)

        arrays, sources, hybrid_counts, hybrid_changed = {}, [], {}, {}
        for layer in layers:
            native_array = np.stack([native_vectors[(layer, row['id'])] for row in rows])
            arrays[f'native_L{layer}'] = native_array
            arrays[f'X_L{layer}'] = np.stack([bare[k]['states'][f'x{layer}'] for k in row_keys])
            for dose in doses:
                selected_vectors, count, changed = {}, 0, False
                for record in records:
                    identifier = record['id']
                    native_count = native_fact_counts[(layer, dose, identifier)]
                    options = [(v, pair) for (pair, fact, ll, dd), v in mean_fact_counts.items()
                               if fact == identifier and ll == layer and dd == dose and v > native_count]
                    options.sort(key=lambda p: (-p[0], p[1]))
                    if options:
                        best_count, pair = options[0]
                        selected_vectors[identifier] = plato_vectors[(pair, identifier, layer)]
                        source = 'plato_' + pair
                        changed = True
                    else:
                        best_count, source = native_count, 'native'
                        selected_vectors[identifier] = native_vectors[(layer, identifier)]
                    count += best_count
                    sources.append({'layer': layer, 'dose': dose, 'id': identifier, 'source': source,
                                    'native_correct': native_count, 'chosen_correct': best_count,
                                    'total': len(variants(record))})
                name = f'hybrid_L{layer}_{_dose_tag(dose)}'
                arrays[name] = np.stack([selected_vectors[r['id']] for r in rows])
                if changed != (not np.array_equal(arrays[name], native_array)):
                    raise RuntimeError('Hybrid source labels and actual targets disagree')
                hybrid_counts[(layer, dose)] = count
                hybrid_changed[(layer, dose)] = changed
            # Convenience alias; selected_write_configs always uses an explicit dose key.
            arrays[f'hybrid_L{layer}'] = arrays[f'hybrid_L{layer}_{_dose_tag(doses[0])}']
        chosen = choose_write_configs(config, native_counts, hybrid_counts, hybrid_changed, baseline, total)
        if not chosen:
            atomic_json(ROOT/'runs'/'oracle_failed.json', {'complete': False, 'contract': oracle_contract,
                        'reason': 'No causal mean-vector configuration improves over baseline',
                        'baseline_training_correct': baseline, 'total': total,
                        'native_oracle_results': native_results, 'plato_results': plato_results,
                        'plato_mean_oracle_results': mean_results})
            raise RuntimeError('No oracle gain: refusing to export compiler targets')

        # Capture EVERY nonfinal MLP input of the selected bare training prompts.
        # These are extra student-only forwards; runtime/capture source is unchanged.
        full_anchors = []
        for record in records:
            for variant in variants(record):
                full_anchors.append(cache.full_nonfinal(runtime, record, variant, layers))
        anchor_diagnostics = {}
        for layer in layers:
            finals = np.stack([s[f'x{layer}'] for s in final_anchor_states])
            chunks = [a['states'][f'nonfinal_x{layer}'] for a in full_anchors]
            chunks.extend(s[f'anchors_x{layer}'] for s in sampled_nonfinal_states)
            nonfinal = np.concatenate(chunks, axis=0)
            captured_count = len(nonfinal)
            if len(nonfinal) > MAX_NONFINAL_ANCHORS:
                indices = np.linspace(0, len(nonfinal)-1, MAX_NONFINAL_ANCHORS, dtype=np.int64)
                nonfinal = nonfinal[indices]
            arrays[f'anchors_X_L{layer}'] = np.concatenate([finals, nonfinal]).astype(np.float32)
            anchor_diagnostics[str(layer)] = {
                'final_anchor_rows': len(finals),
                'full_selected_prompt_nonfinal_rows': sum(len(a['states'][f'nonfinal_x{layer}']) for a in full_anchors),
                'additional_sampled_guard_nonfinal_rows': sum(len(s[f'anchors_x{layer}']) for s in sampled_nonfinal_states),
                'nonfinal_rows_captured': captured_count, 'nonfinal_rows_used': len(nonfinal),
                'nonfinal_cap': MAX_NONFINAL_ANCHORS,
                'cap_rule': 'uniform deterministic linspace indices if count exceeds cap',
                'total_anchor_rows': len(finals)+len(nonfinal),
                'full_capture_exclusion': 'final prompt token only; subject and chat delimiters included',
            }
        for layer in layers:
            if runtime.weight_hashes(layer) != base_artifacts[str(layer)]['weight_sha256']:
                raise RuntimeError('Oracle stage unexpectedly changed model weights')
        if _contract(selection) != contract:
            raise RuntimeError('Oracle source/input changed during generation')
        target_path = ROOT/'runs'/'oracle_targets.npz'
        if any(not np.isfinite(a).all() for a in arrays.values()):
            raise RuntimeError('Nonfinite compiler targets')
        atomic_npz(target_path, **arrays)
        artifact_hashes = {str(target_path.relative_to(ROOT)): digest(target_path)}
        artifact_hashes.update({r['path']: r['sha256'] for r in base_artifacts.values()})
        result = {'complete': True, 'contract': oracle_contract, 'rows': rows, 'groups': groups,
                  'selected_write_configs': chosen, 'targets_are_unscaled': True,
                  'selection_policy': 'At most two distinct write layers; best dose at each by oracle count, then lower dose; layers ranked by oracle count then earlier layer.',
                  'baseline_training_correct': baseline, 'total': total,
                  'native_oracle_summary': [{'layer': l, 'dose': d, 'correct': n, 'total': total}
                                             for (l, d), n in native_counts.items()],
                  'native_oracle_results': native_results,
                  'plato_results': plato_results, 'plato_eligible_fact_pair_count': len(plato_eligible),
                  'plato_mean_oracle_results': mean_results, 'hybrid_sources': sources,
                  'hybrid_oracle_summary': [{'layer': l, 'dose': d, 'correct': n, 'total': total,
                                             'differs_from_native': hybrid_changed[(l, d)]}
                                            for (l, d), n in hybrid_counts.items()],
                  'plato_contributes_to_selected_configs': any(c['mode'] == 'hybrid' for c in chosen),
                  'anchor_sources': anchor_sources, 'anchor_diagnostics': anchor_diagnostics,
                  'capture_provenance': provenance, 'base_mlp_artifacts': base_artifacts,
                  'artifact_sha256': artifact_hashes, 'runtime': runtime.metadata,
                  'new_oracle_calls': cache.calls, 'cached_oracle_calls': cache.hits,
                  'seconds': time.monotonic()-started,
                  'interpretation': 'Training-only causal intervention test; no held-out transfer or standalone-weight claim.'}
        atomic_json(result_path, result)
        announce(stage='oracle_complete', baseline=baseline, total=total, selected=chosen,
                 plato_contributes=result['plato_contributes_to_selected_configs'])
        return result
    finally:
        runtime.close()


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--fit-maps', action='store_true')
    modes.add_argument('--run', action='store_true')
    args = parser.parse_args()
    config = read_json(ROOT/'experiment.json')
    (fit_maps if args.fit_maps else run_oracles)(config)


if __name__ == '__main__':
    main()
