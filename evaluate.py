#!/usr/bin/env python3
"""Bare-prompt validation, frozen selection, and a separate sealed final test.

No teacher, reference fact, activation vector, or hook is used at inference.
Validation never opens sealed data. The final-test entry point creates an
immutable test-start receipt before reading any sealed file. Per-generation
caches bind code, model, weights, data and the exact bare prompt.
"""
from __future__ import annotations

import argparse
import copy
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
from pathlib import Path

from common import (ROOT, announce, atomic_json, canonical_hash, digest, jsonl,
                    load_npz, read_json)
from fit_memories import memory_hash, shuffled_control
from runtime import Runtime
from scoring import score_answer


CORE_SOURCES = ('experiment.json', 'common.py', 'runtime.py', 'scoring.py',
                'keyed_memory.py', 'aligned_key.py', 'oracle_stage.py',
                'fit_memories.py', 'evaluate.py', 'fit_refinement.py',
                'capture_generic_anchors.py', 'refinement_protocol.json')
OPTIONAL_SOURCES = ('export.py', 'replay.py', 'replay_export.py', 'export_checkpoint.py',
                    'generic_probe.py', 'preservation_protocol.json', 'data/generic_manifest.json',
                    'runs/preflight.json', 'runs/model_integrity.json', 'runs/fact_audit.json',
                    'data/evaluation_aliases.json')
PRODUCER_FILES = ('runs/training_selection.json', 'runs/oracle_results.json',
                  'runs/oracle_targets.npz', 'runs/candidates.json', 'data/MANIFEST.json',
                  'runs/generic_fit_anchors.json', 'runs/generic_fit_anchors.npz',
                  'data/generic_fit.jsonl', 'data/generic_fit_manifest.json',
                  'runs/refinement_origin.json')
GROUPS = ('edit', 'locality', 'same_subject_control')


@contextmanager
def evaluation_lock():
    path = ROOT/'runs'/'evaluation.lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another evaluator holds the experiment lock') from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def exclusive_json(path, value):
    """Atomic, exclusive publication; an existing frozen value must be equal."""
    path = Path(path)
    if path.exists():
        if read_json(path) != value:
            raise RuntimeError(f'Cannot replace a different frozen artifact: {path}')
        return
    import os
    import tempfile
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False, encoding='utf-8') as stream:
            temporary = stream.name
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)


def producer_contract():
    sources = {name: digest(ROOT/name) for name in CORE_SOURCES + PRODUCER_FILES}
    sources.update({name: digest(ROOT/name) for name in OPTIONAL_SOURCES if (ROOT/name).exists()})
    manifest = read_json(ROOT/'data'/'MANIFEST.json')
    data = {}
    sealed = {}
    for name, entry in manifest['files'].items():
        path = 'data/' + name
        if entry.get('sealed'):
            # Commitments come from the prebuilt manifest. Do not open the seal.
            sealed[path] = entry['sha256']
        else:
            actual = digest(ROOT/path)
            if actual != entry['sha256']:
                raise RuntimeError(f'Data differs from its frozen manifest: {path}')
            data[path] = actual
    generic_manifest_path = ROOT/'data'/'generic_manifest.json'
    preservation = (ROOT/'preservation_protocol.json').exists()
    if preservation:
        if not generic_manifest_path.exists():
            raise RuntimeError('The registered preservation probe requires its dataset manifest')
        generic_manifest = read_json(generic_manifest_path)
        for name, entry in generic_manifest['files'].items():
            path = name if name.startswith('data/') else 'data/' + name
            if entry.get('sealed') or '/sealed/' in path:
                sealed[path] = entry['sha256']
            else:
                actual = digest(ROOT/path)
                if actual != entry['sha256']:
                    raise RuntimeError(f'Generic data differs from its manifest: {path}')
                data[path] = actual
    config = read_json(ROOT/'experiment.json')
    refinement = read_json(ROOT/'refinement_protocol.json')
    if (refinement.get('registered_before_v3_generation') is not True
            or refinement.get('diagnostics_eligible_for_selection') is not False):
        raise RuntimeError('The refinement protocol must be registered and exclude diagnostics')
    fit_manifest = read_json(ROOT/'data'/'generic_fit_manifest.json')
    if (not fit_manifest.get('complete') or fit_manifest.get('file') != 'data/generic_fit.jsonl'
            or fit_manifest['sha256'] != digest(ROOT/'data'/'generic_fit.jsonl')
            or fit_manifest['protocol_sha256'] != digest(ROOT/'refinement_protocol.json')):
        raise RuntimeError('Generic fitting data differs from its registered manifest')
    return {'source_sha256': sources, 'data_sha256': data,
            'sealed_expected_sha256': sealed,
            'model': {'path': config['student_path'], 'revision': config['student_revision']},
            'generation': {'max_new_tokens': 32, 'do_sample': False, 'enable_thinking': False},
            'preservation_probe_required': preservation,
            'validation_preservation_gate_required': True,
            'maximum_validation_perplexity_ratio': float(refinement['maximum_validation_perplexity_ratio']),
            'evaluation_aliases_registered': (ROOT/'data'/'evaluation_aliases.json').exists()}


def verify_contract(contract, include_sealed=False):
    alias_registered = contract.get('evaluation_aliases_registered',
                                    'data/evaluation_aliases.json' in contract.get('source_sha256', {}))
    if (ROOT/'data'/'evaluation_aliases.json').exists() != alias_registered:
        raise RuntimeError('Evaluation alias registry presence changed after freezing')
    for group in ('source_sha256', 'data_sha256'):
        for name, expected in contract[group].items():
            if digest(ROOT/name) != expected:
                raise RuntimeError(f'Frozen {group} changed: {name}')
    if include_sealed:
        if not (ROOT/'runs'/'test_started.json').exists():
            raise RuntimeError('Cannot inspect sealed bytes before the test-start freeze')
        for name, expected in contract['sealed_expected_sha256'].items():
            if digest(ROOT/name) != expected:
                raise RuntimeError(f'Sealed data differs from its commitment: {name}')


def bare_case(record, variant, group):
    item = variant['completion']
    prompt = item['prompt']
    if 'reference fact:' in prompt.casefold():
        raise RuntimeError('An evaluation prompt contains reference-fact support')
    subject = record['subject']; span = item['subject_span']
    if prompt[span[0]:span[1]] != subject:
        raise RuntimeError('Invalid evaluation subject span')
    # The runtime receives no gold labels and no hidden support fields. Scoring
    # below is outside generation, with labels retained in the evaluation case.
    safe_record = {'id': record['id'], 'subject': subject}
    safe_variant = {'id': variant['id'], 'completion': {
        'prompt': prompt, 'subject_span': list(span), 'answers': [], 'competitors': []}}
    case = {'case_id': f"{group}/{record['id']}/{variant['id']}", 'group': group,
            'fact_id': record['id'], 'subject': subject, 'variant_id': variant['id'],
            'relation': record.get('relation'), 'control_kind': record.get('control_kind'),
            'record': safe_record, 'variant': safe_variant,
            'answers': list(item['answers']), 'competitors': list(item.get('competitors', [])),
            'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest()}
    return case


def selected_records(path, selected_ids):
    records = {row['id']: row for row in jsonl(path)}
    if not set(selected_ids).issubset(records):
        raise RuntimeError(f'Selected edit subjects missing from {path}')
    return [records[ident] for ident in selected_ids]


def apply_evaluation_aliases(cases):
    """Extend source-supported labels and exclusions without changing inference.

    The frozen scorer remains conservative when an accepted alias is nested
    inside a negated competitor: e.g. "Delhi, not New Delhi" is flagged for
    review. No evaluation-only rewrite or automatic override is applied.
    """
    path = ROOT/'data'/'evaluation_aliases.json'
    if not path.exists():
        return cases
    registry = read_json(path)
    if registry.get('schema_version') != 1 or registry.get('established_before_validation') is not True:
        raise RuntimeError('Evaluation aliases must be source-established before validation')
    aliases = registry.get('aliases')
    competitors = registry.get('competitors', {})
    for mapping in (aliases, competitors):
        if not isinstance(mapping, dict) or any(
                not isinstance(ident, str) or not isinstance(values, list)
                or any(not isinstance(value, str) or not value.strip() for value in values)
                for ident, values in mapping.items()):
            raise ValueError('Invalid evaluation alias/competitor registry')
    for case in cases:
        extra = aliases.get(case['fact_id'], [])
        case['evaluation_aliases_added'] = [value for value in extra if value not in case['answers']]
        case['answers'] = list(dict.fromkeys([*case['answers'], *extra]))
        other = competitors.get(case['fact_id'], [])
        case['evaluation_competitors_added'] = [value for value in other if value not in case['competitors']]
        case['competitors'] = list(dict.fromkeys([*case['competitors'], *other]))
    return cases


def build_cases(stage, selected_ids):
    if stage == 'validation':
        edits = selected_records(ROOT/'data'/'edit_validation.jsonl', selected_ids)
        locality = jsonl(ROOT/'data'/'locality_anchors.jsonl')
        expected_edit_variants = 2
    elif stage == 'test':
        if not (ROOT/'runs'/'test_started.json').exists():
            raise RuntimeError('Cannot open sealed data before the test-start freeze')
        edits = selected_records(ROOT/'data'/'sealed'/'edit_test.jsonl', selected_ids)
        locality = jsonl(ROOT/'data'/'sealed'/'locality_test.jsonl')
        expected_edit_variants = 3
    else:
        raise ValueError('Unknown evaluation stage')
    if any(len(row['variants']) != expected_edit_variants for row in edits):
        raise RuntimeError('Unexpected edit paraphrase count')
    controls = [row for row in jsonl(ROOT/'data'/'same_subject_controls.jsonl')
                if row.get('edit_fact_id') in selected_ids]
    if len(controls) != len(selected_ids):
        raise RuntimeError('Each selected fact requires one same-subject control')
    cases = [bare_case(record, variant, group)
             for group, records in [('edit', edits), ('locality', locality), ('same_subject_control', controls)]
             for record in records for variant in record['variants']]
    if len({case['case_id'] for case in cases}) != len(cases):
        raise RuntimeError('Duplicate evaluation case IDs')
    return apply_evaluation_aliases(cases)


def summarize(rows, baseline=None):
    base = {} if baseline is None else {row['case_id']: row for row in baseline}
    result = {}
    for group in GROUPS:
        items = [row for row in rows if row['group'] == group]
        result[group] = {'total': len(items), 'correct': sum(bool(row['correct']) for row in items),
                         'recovered': 0, 'regressed': 0, 'output_changed': 0,
                         'recovered_case_ids': [], 'regressed_case_ids': [], 'changed_case_ids': []}
        if baseline is not None:
            for row in items:
                old = base[row['case_id']]
                if row['correct'] and not old['correct']:
                    result[group]['recovered_case_ids'].append(row['case_id'])
                if old['correct'] and not row['correct']:
                    result[group]['regressed_case_ids'].append(row['case_id'])
                if row['prediction'] != old['prediction']:
                    result[group]['changed_case_ids'].append(row['case_id'])
            for key, ids in [('recovered', 'recovered_case_ids'), ('regressed', 'regressed_case_ids'),
                             ('output_changed', 'changed_case_ids')]:
                result[group][key] = len(result[group][ids])
    return result


def validation_behavior_eligible(metrics, baseline_metrics):
    return (metrics['edit']['correct'] > baseline_metrics['edit']['correct']
            and metrics['locality']['regressed'] == 0
            and metrics['same_subject_control']['regressed'] == 0)


def diagnostic_candidate(spec):
    # A zero dose is never an eligible knowledge-writing candidate, even if a
    # malformed producer forgot to set its explicit diagnostic flag.
    return bool(spec.get('diagnostic_only')) or float(spec.get('dose', 1.0)) == 0.0


def validation_eligible(metrics, baseline_metrics, preservation=None, *, diagnostic_only=False):
    if diagnostic_only or not validation_behavior_eligible(metrics, baseline_metrics):
        return False
    if preservation is None:
        return False
    ratio, maximum = preservation['perplexity_ratio'], preservation['maximum_ratio']
    return (math.isfinite(ratio) and math.isfinite(maximum) and ratio <= maximum
            and preservation['passes_preservation_gate'] is True)


def rank_candidate(report):
    spec = report['candidate']; metrics = report['metrics']
    outside_changes = metrics['locality']['output_changed'] + metrics['same_subject_control']['output_changed']
    return (-metrics['edit']['correct'], outside_changes, int(spec['layer']),
            float(spec['dose']), float(spec['key_ridge']), float(spec['locality_weight']), spec['id'])


def _artifact(spec):
    path = ROOT/spec['artifact']
    if digest(path) != spec['artifact_sha256']:
        raise RuntimeError(f"Edited memory file changed: {spec['id']}")
    memory = load_npz(path)
    if memory_hash(memory) != spec['memory_sha256']:
        raise RuntimeError(f"Edited memory tensors changed: {spec['id']}")
    return memory


def restore(runtime, snapshots, expected):
    actual = runtime.restore_weights(snapshots)
    if actual != expected:
        raise RuntimeError('Base MLP snapshots did not restore exactly')


def activate(runtime, snapshots, base_hashes, spec):
    restore(runtime, snapshots, base_hashes)
    actual = copy.deepcopy(base_hashes)
    if spec is None:
        return {'actual_weight_sha256': actual, 'actual_patch': None}
    receipt = runtime.apply_memory(int(spec['layer']), _artifact(spec))
    actual[str(spec['layer'])] = receipt['weight_sha256']
    return {'actual_weight_sha256': actual, 'actual_patch': receipt}


def evaluate_arm(runtime, cases, stage, name, contract, activation, candidate=None):
    directory = ROOT/'runs'/stage/name
    directory.mkdir(parents=True, exist_ok=True)
    header = {'stage': stage, 'arm': name, 'producer_contract': contract,
              'candidate': candidate, 'actual_weight_sha256': activation['actual_weight_sha256']}
    header_hash = canonical_hash(header)
    exclusive_json(directory/'manifest.json', {'complete_contract': True, 'contract': header,
                                              'contract_sha256': header_hash})
    rows = []
    for index, case in enumerate(cases):
        case_hash = canonical_hash(case)
        path = directory/(hashlib.sha256(case['case_id'].encode()).hexdigest()+'.json')
        call_contract = {'arm_contract_sha256': header_hash, 'case_sha256': case_hash}
        if path.exists():
            saved = read_json(path)
            if not saved.get('complete') or saved['contract'] != call_contract:
                raise RuntimeError(f'Stale generation cache: {path}')
            row = saved['result']
            detail = score_answer(row['prediction'], case['answers'], case['competitors'])
            if row['case_id'] != case['case_id'] or row['score_detail'] != detail or row['correct'] != detail['correct']:
                raise RuntimeError(f'Corrupt or unrepeatable cached score: {path}')
        else:
            generated = runtime.generate(case['record'], case['variant'], supported=False,
                                         capture=False, intervention=None, max_new_tokens=32)
            if (generated.get('supported') or 'states' in generated or 'intervention' in generated
                    or generated['prompt_sha256'] != case['prompt_sha256']):
                raise RuntimeError('Evaluation was not the exact bare, unhooked prompt')
            detail = score_answer(generated['prediction'], case['answers'], case['competitors'])
            row = {key: case[key] for key in ('case_id', 'group', 'fact_id', 'subject', 'variant_id',
                                             'relation', 'control_kind', 'answers', 'competitors', 'prompt_sha256')}
            row.update(prompt=case['variant']['completion']['prompt'], prediction=generated['prediction'],
                       correct=detail['correct'], score_detail=detail,
                       evaluation_aliases_added=case.get('evaluation_aliases_added', []),
                       evaluation_competitors_added=case.get('evaluation_competitors_added', []),
                       generation={key: value for key, value in generated.items() if key not in ('prediction', 'correct')})
            atomic_json(path, {'complete': True, 'contract': call_contract, 'result': row})
        rows.append(row)
        if (index + 1) % 20 == 0 or index + 1 == len(cases):
            announce(stage=stage, arm=name, completed=index+1, total=len(cases))
    return rows


def matched_native(winner, candidates):
    fields = ('layer', 'dose', 'key_ridge', 'locality_weight')
    matches = [spec for spec in candidates if spec['mode'] == 'native' and not diagnostic_candidate(spec)
               and all(spec[key] == winner[key] for key in fields)
               and spec.get('anchor_policy') == winner.get('anchor_policy')]
    if not matches:
        raise RuntimeError('Selected candidate lacks a matched native control')
    return sorted(matches, key=lambda spec: spec['id'])[0]


def preservation_probe(runtime, snapshots, base_hashes, selected, stage, contract):
    if not contract.get('preservation_probe_required'):
        return None
    from generic_probe import measure
    policy = read_json(ROOT/'preservation_protocol.json')
    relative_path = ('data/generic_validation.jsonl' if stage == 'validation'
                     else 'data/sealed/generic_test.jsonl')
    if stage == 'test' and not (ROOT/'runs'/'test_started.json').exists():
        raise RuntimeError('Generic test remains sealed until test-start freeze')
    if stage not in ('validation', 'test'):
        raise ValueError('Unknown preservation probe stage')
    result = {}
    for name, spec in [('base', None), ('selected', selected)]:
        activation = activate(runtime, snapshots, base_hashes, spec)
        # Validation can score several distinct candidates. The base cache is
        # shared, but selected-arm validation caches bind a complete candidate.
        # Final test retains the established generic_probe_selected.json API.
        suffix = ('_candidate_' + canonical_hash(spec)
                  if stage == 'validation' and spec is not None else '')
        cache = ROOT/'runs'/stage/f'generic_probe_{name}{suffix}.json'
        probe_contract = {'producer_contract': contract, 'dataset_sha256': digest(ROOT/relative_path),
                          'actual_weight_sha256': activation['actual_weight_sha256'],
                          'max_tokens': int(policy['max_tokens_per_paragraph'])}
        if stage == 'validation' and spec is not None:
            probe_contract['candidate_sha256'] = canonical_hash(spec)
        if cache.exists():
            saved = read_json(cache)
            if saved.get('contract') != probe_contract or not saved.get('complete'):
                raise RuntimeError('Generic language probe cache contract changed')
            result[name] = saved['result']
        else:
            result[name] = measure(runtime, ROOT/relative_path,
                                   max_tokens=int(policy['max_tokens_per_paragraph']))
            atomic_json(cache, {'complete': True, 'contract': probe_contract, 'result': result[name]})
    result['perplexity_ratio'] = result['selected']['perplexity'] / result['base']['perplexity']
    result['maximum_ratio'] = (float(contract['maximum_validation_perplexity_ratio'])
                               if stage == 'validation' else
                               1.0 + float(policy['maximum_relative_test_perplexity_increase_for_promotion']))
    result['gate_applied'] = stage == 'test' or not diagnostic_candidate(selected)
    result['passes_preservation_gate'] = result['perplexity_ratio'] <= result['maximum_ratio']
    result['used_for_candidate_selection'] = stage == 'validation' and not diagnostic_candidate(selected)
    result['diagnostic_only'] = stage == 'validation' and diagnostic_candidate(selected)
    restore(runtime, snapshots, base_hashes)
    return result


def validate():
    runs = ROOT/'runs'
    if (runs/'test_started.json').exists():
        raise RuntimeError('Validation/selection cannot run after the final test has started')
    if (runs/'selection.json').exists():
        frozen = read_json(runs/'selection.json')
        verify_contract(frozen['contract'])
        announce(stage='validation_already_frozen', selection_eligible=frozen['selection_eligible'])
        return frozen
    contract = producer_contract()
    if not contract.get('preservation_probe_required'):
        raise RuntimeError('The refinement requires a generic validation preservation probe')
    selection = read_json(runs/'training_selection.json')
    manifest = read_json(runs/'candidates.json')
    if not selection.get('complete') or not manifest.get('complete'):
        raise RuntimeError('Training selection and compiled candidates must be complete')
    selected_ids = selection['edit_ids']
    candidates = manifest['candidates']
    if not candidates:
        raise RuntimeError('No compiled candidates')
    if not any(not diagnostic_candidate(spec) for spec in candidates):
        raise RuntimeError('No non-diagnostic compiled candidates')
    cases = build_cases('validation', selected_ids)
    layers = sorted({int(spec['layer']) for spec in candidates})
    runtime = Runtime(contract['model']['path'], layers=())
    snapshots = None
    try:
        snapshots = runtime.snapshot_weights(layers)
        base_hashes = {str(layer): runtime.weight_hashes(layer) for layer in layers}
        base_activation = activate(runtime, snapshots, base_hashes, None)
        baseline = evaluate_arm(runtime, cases, 'validation', 'base', contract, base_activation)
        base_metrics = summarize(baseline)
        reports, diagnostics = [], []
        seen_actual = {}
        all_actual = set()
        for spec in candidates:
            activation = activate(runtime, snapshots, base_hashes, spec)
            actual_key = canonical_hash(activation['actual_weight_sha256'])
            all_actual.add(actual_key)
            if diagnostic_candidate(spec):
                preservation = preservation_probe(runtime, snapshots, base_hashes, spec,
                                                    'validation', contract)
                diagnostic = {'candidate': spec, **activation, 'predictions': [], 'metrics': None,
                              'diagnostic_only': True, 'selection_eligible': False,
                              'preservation': preservation, 'factual_evaluation_skipped': True,
                              'reason': 'Zero-dose/unit-replacement diagnostic; never eligible for selection.'}
                diagnostics.append(diagnostic)
                announce(stage='validation_preservation_diagnostic', candidate=spec['id'],
                         perplexity_ratio=preservation['perplexity_ratio'], selection_eligible=False)
                continue
            duplicate = seen_actual.get(actual_key)
            if duplicate is not None:
                predictions = copy.deepcopy(duplicate['predictions'])
            else:
                predictions = evaluate_arm(runtime, cases, 'validation', spec['id'], contract,
                                           activation, candidate=spec)
            metrics = summarize(predictions, baseline)
            behavior_eligible = validation_behavior_eligible(metrics, base_metrics)
            preservation = (preservation_probe(runtime, snapshots, base_hashes, spec, 'validation', contract)
                            if behavior_eligible else None)
            report = {'candidate': spec, **activation, 'predictions': predictions,
                      'metrics': metrics, 'behavioral_validation_eligible': behavior_eligible,
                      'preservation': preservation, 'preservation_evaluated': preservation is not None,
                      'preservation_skipped_reason': None if behavior_eligible else 'Factual/locality gate failed',
                      'diagnostic_only': False,
                      'selection_eligible': validation_eligible(metrics, base_metrics, preservation),
                      'deduplicated_from': None if duplicate is None else duplicate['candidate']['id']}
            reports.append(report)
            seen_actual.setdefault(actual_key, report)
            announce(stage='validation_candidate', candidate=spec['id'], metrics=metrics,
                     behavioral_validation_eligible=behavior_eligible,
                     perplexity_ratio=None if preservation is None else preservation['perplexity_ratio'],
                     selection_eligible=report['selection_eligible'], deduplicated_from=report['deduplicated_from'])
        eligible = sorted([report for report in reports if report['selection_eligible']], key=rank_candidate)
        best = sorted(reports, key=rank_candidate)[0]
        chosen = eligible[0] if eligible else None
        preservation = None if chosen is None else chosen['preservation']
        report = {'complete': True, 'stage': 'validation', 'contract': contract,
                  'selected_edit_ids': selected_ids, 'case_count': len(cases),
                  'baseline': {'predictions': baseline, 'metrics': base_metrics, **base_activation},
                  'candidates': reports, 'diagnostic_candidates': diagnostics,
                  'unique_actual_weight_hashes': len(all_actual),
                  'unique_factual_candidate_weight_hashes': len(seen_actual),
                  'selection_eligible': chosen is not None,
                  'selected_candidate_id': None if chosen is None else chosen['candidate']['id'],
                  'best_diagnostic_candidate_id': best['candidate']['id'],
                  'preservation': preservation,
                  'seal_opened': False,
                  'selection_rule': 'Exclude diagnostics. Require strict edit gain, zero individual locality/control regressions, and generic validation perplexity ratio within the registered maximum. Rank passing candidates by edit correct, outside output changes, layer, dose, ridge, locality weight, ID.'}
        verify_contract(contract)
        atomic_json(runs/'validation_results.json', report)
        arms = {}
        if chosen is not None:
            winner = chosen['candidate']
            native = matched_native(winner, candidates)
            shuffled = shuffled_control(winner)
            for name, spec in [('selected', winner), ('native_matched', native), ('shuffled', shuffled)]:
                activation = activate(runtime, snapshots, base_hashes, spec)
                arms[name] = {'candidate': spec, **activation}
        restore(runtime, snapshots, base_hashes)
        verify_contract(contract)
        frozen = {'schema_version': 2, 'complete': True, 'selection_eligible': chosen is not None,
                  'eligible': chosen is not None,
                  'selected': None if chosen is None else chosen['candidate'],
                  'selected_candidate_id': report['selected_candidate_id'],
                  'best_diagnostic_candidate_id': report['best_diagnostic_candidate_id'],
                  'selected_edit_ids': selected_ids, 'contract': contract, 'arms': arms,
                  'base_weight_sha256': base_hashes, 'modified_layers': layers,
                  'validation_results_sha256': digest(runs/'validation_results.json'),
                  'test_started': False, 'promote': False,
                  'control_scope': 'Same-subject controls are reused development controls; some test spelling rather than a different factual relation.'}
        exclusive_json(runs/'selection.json', frozen)
        exclusive_json(runs/'selection_hash.json', {'selection_sha256': digest(runs/'selection.json')})
        announce(stage='validation_complete', selection_eligible=frozen['selection_eligible'],
                 selected=frozen['selected_candidate_id'], best_diagnostic=frozen['best_diagnostic_candidate_id'])
        return frozen
    finally:
        try:
            if snapshots is not None:
                runtime.restore_weights(snapshots)
        finally:
            runtime.close()


def prepare_test():
    """Verify and freeze first; only this return permits opening sealed data."""
    runs = ROOT/'runs'
    frozen = read_json(runs/'selection.json')
    selection_sha = digest(runs/'selection.json')
    if read_json(runs/'selection_hash.json')['selection_sha256'] != selection_sha:
        raise RuntimeError('Selection changed after freezing')
    if not frozen.get('complete') or not frozen.get('selection_eligible'):
        raise RuntimeError('No validation-eligible candidate; final test remains sealed')
    verify_contract(frozen['contract'])
    if digest(runs/'validation_results.json') != frozen['validation_results_sha256']:
        raise RuntimeError('Validation report changed after selection')
    for arm in frozen['arms'].values():
        _artifact(arm['candidate'])
    started = {'schema_version': 2, 'selection_sha256': selection_sha,
               'contract_sha256': canonical_hash(frozen['contract']),
               'selected_candidate_id': frozen['selected_candidate_id'],
               'sealed_expected_sha256': frozen['contract']['sealed_expected_sha256'],
               'rule': 'No selection changes or tuning after this receipt exists.'}
    exclusive_json(runs/'test_started.json', started)
    verify_contract(frozen['contract'], include_sealed=True)
    return frozen


def test_promotion(metrics, preservation=None):
    selected, base, shuffled = metrics['selected'], metrics['base'], metrics['shuffled']
    checks = {
        'edit_strictly_above_base': selected['edit']['correct'] > base['edit']['correct'],
        'unrelated_no_net_loss': selected['locality']['correct'] >= base['locality']['correct'],
        'reused_controls_no_individual_regressions': selected['same_subject_control']['regressed'] == 0,
        'selected_above_shuffled': selected['edit']['correct'] > shuffled['edit']['correct'],
    }
    if preservation is not None:
        checks['generic_perplexity_within_registered_limit'] = preservation['passes_preservation_gate']
    return checks, all(checks.values())


def test():
    frozen = prepare_test()
    contract = frozen['contract']; runs = ROOT/'runs'
    cases = build_cases('test', frozen['selected_edit_ids'])
    runtime = Runtime(contract['model']['path'], layers=())
    snapshots = None
    try:
        snapshots = runtime.snapshot_weights(frozen['modified_layers'])
        base_hashes = {str(layer): runtime.weight_hashes(layer) for layer in frozen['modified_layers']}
        if base_hashes != frozen['base_weight_sha256']:
            raise RuntimeError('Fresh student base weights differ from validation')
        activation = activate(runtime, snapshots, base_hashes, None)
        baseline = evaluate_arm(runtime, cases, 'test', 'base', contract, activation)
        arms = {'base': {'candidate': None, **activation, 'predictions': baseline,
                         'metrics': summarize(baseline)}}
        seen = {canonical_hash(base_hashes): 'base'}
        for name in ('selected', 'native_matched', 'shuffled'):
            arm = frozen['arms'][name]; spec = arm['candidate']
            activation = activate(runtime, snapshots, base_hashes, spec)
            if activation['actual_weight_sha256'] != arm['actual_weight_sha256']:
                raise RuntimeError(f'Frozen actual BF16 weights changed: {name}')
            actual_key = canonical_hash(activation['actual_weight_sha256'])
            duplicate = seen.get(actual_key)
            rows = (copy.deepcopy(arms[duplicate]['predictions']) if duplicate is not None
                    else evaluate_arm(runtime, cases, 'test', name, contract, activation, candidate=spec))
            arms[name] = {'candidate': spec, **activation, 'predictions': rows,
                          'metrics': summarize(rows, baseline), 'identical_weights_to': duplicate}
            seen.setdefault(actual_key, name)
        preservation = preservation_probe(runtime, snapshots, base_hashes,
                                           frozen['arms']['selected']['candidate'], 'test', contract)
        restore(runtime, snapshots, base_hashes)
        verify_contract(contract, include_sealed=True)
        if digest(runs/'selection.json') != read_json(runs/'test_started.json')['selection_sha256']:
            raise RuntimeError('Selection changed while test was running')
        metrics = {name: arm['metrics'] for name, arm in arms.items()}
        checks, passed = test_promotion(metrics, preservation)
        result = {'schema_version': 2, 'complete': True, 'stage': 'test',
                  'selection_sha256': digest(runs/'selection.json'),
                  'test_started_sha256': digest(runs/'test_started.json'),
                  'contract': contract, 'selected_edit_ids': frozen['selected_edit_ids'],
                  'case_count': len(cases), 'case_order': [case['case_id'] for case in cases],
                  'arms': arms, 'metrics': metrics, 'promotion_checks': checks,
                  'preservation': preservation,
                  'behavioral_gate_passed': passed, 'preliminary_promote': passed,
                  'promote': False, 'fresh_export_replay_verified': False,
                  'promotion_pending': 'Fresh complete-checkpoint export and exact replay verification',
                  'same_subject_controls_independent': False,
                  'teacher_loaded': False, 'reference_context_used': False,
                  'runtime_hooks_used': False, 'base_weights_restored': True,
                  'scope': 'Three withheld phrasings per written fact; unrelated locality subjects; reused same-subject development controls. Not whole-model knowledge retention.'}
        atomic_json(runs/'test_results.json', result)
        announce(stage='test_complete', metrics=metrics, behavioral_gate_passed=passed,
                 fresh_export_replay_verified=False)
        return result
    finally:
        try:
            if snapshots is not None:
                runtime.restore_weights(snapshots)
        finally:
            runtime.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--validation', action='store_true')
    group.add_argument('--test', action='store_true')
    args = parser.parse_args()
    with evaluation_lock():
        validate() if args.validation else test()


if __name__ == '__main__':
    main()
