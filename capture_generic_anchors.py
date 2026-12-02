#!/usr/bin/env python3
"""Capture raw-text layer-23 MLP inputs for a separate preservation refinement.

Reads data/generic_fit.jsonl and development generic_validation.jsonl only.
Never opens sealed data. No chat template, teacher, generation, gradient, or
parameter update is used. Run in the new experiment directory with its Runtime.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import time

import numpy as np

from common import (ROOT, announce, atomic_json, atomic_npz, canonical_hash,
                    digest, jsonl, load_npz, read_json)


LAYER = 23
MAX_TOKENS = 256
MAX_ROWS = 8192


def row_positions(lengths, maximum=MAX_ROWS):
    """Uniform deterministic sampling over all token rows, preserving order."""
    lengths = np.asarray(lengths, dtype=np.int64)
    if lengths.ndim != 1 or not len(lengths) or np.any(lengths < 1) or maximum < 1:
        raise ValueError('Positive nonempty paragraph lengths and row cap required')
    total = int(lengths.sum())
    selected = np.linspace(0, total - 1, min(total, int(maximum)), dtype=np.int64)
    if len(np.unique(selected)) != len(selected):
        raise RuntimeError('Deterministic sampler produced duplicate positions')
    offsets = np.concatenate(([0], np.cumsum(lengths)))
    result = [selected[(selected >= offsets[i]) & (selected < offsets[i + 1])] - offsets[i]
              for i in range(len(lengths))]
    if sum(len(x) for x in result) != min(total, int(maximum)):
        raise RuntimeError('Deterministic sampling lost token rows')
    return result


def checked_dataset():
    path = ROOT / 'data' / 'generic_fit.jsonl'
    validation_path = ROOT / 'data' / 'generic_validation.jsonl'
    fit_manifest_path = ROOT / 'data' / 'generic_fit_manifest.json'
    protocol_path = ROOT / 'refinement_protocol.json'
    fit_manifest = read_json(fit_manifest_path)
    protocol = read_json(protocol_path)
    if (not fit_manifest.get('complete') or fit_manifest['file'] != 'data/generic_fit.jsonl'
            or fit_manifest['sha256'] != digest(path)
            or fit_manifest['protocol_sha256'] != digest(protocol_path)
            or fit_manifest['validation_sha256'] != digest(validation_path)
            or fit_manifest['generic_manifest_sha256'] != digest(ROOT / 'data' / 'generic_manifest.json')
            or fit_manifest['source_provenance_sha256'] != digest(ROOT / 'data' / 'source_provenance.jsonl')):
        raise RuntimeError('Generic fitting inputs differ from the registered fit manifest')
    if (protocol['write_layer'] != LAYER or protocol['generic_fit_max_tokens'] != MAX_TOKENS
            or protocol['generic_fit_max_rows'] != MAX_ROWS):
        raise RuntimeError('Capture settings differ from the registered refinement protocol')
    rows = jsonl(path)
    validation = jsonl(validation_path)
    # Article titles are public metadata commitments, not sealed test text.
    generic_manifest = read_json(ROOT / 'data' / 'generic_manifest.json')
    excluded_articles = {str(article).strip().casefold()
                         for item in generic_manifest['files'].values()
                         for article in item.get('articles', [])}
    if not rows or not validation:
        raise ValueError('Fit and development preservation datasets must be nonempty')
    actual_articles = sorted({row['source_article'] for row in rows})
    if (len(rows) != protocol['generic_fit_paragraphs'] or len(rows) != fit_manifest['paragraphs']
            or len(actual_articles) != fit_manifest['distinct_articles']
            or actual_articles != fit_manifest['articles']):
        raise RuntimeError('Generic fitting paragraphs or article identities changed')
    validation_articles = {str(row['source_article']).strip().casefold() for row in validation}
    validation_ids = {row['id'] for row in validation}
    validation_text = {hashlib.sha256(row['text'].encode()).hexdigest() for row in validation}
    seen_ids = set(); seen_text = set()
    for row in rows:
        text = row['text']; ident = row['id']
        article = str(row['source_article']).strip().casefold()
        text_sha = hashlib.sha256(text.encode()).hexdigest()
        if row.get('source_split') != 'train' or not article or not text.strip():
            raise ValueError('Generic fitting requires nonempty ordinary training paragraphs')
        if ident in seen_ids or text_sha in seen_text:
            raise ValueError('Duplicate fit paragraph ID or text')
        if (article in excluded_articles or article in validation_articles or ident in validation_ids
                or text_sha in validation_text):
            raise ValueError('Generic fitting overlaps held-out preservation articles or development text')
        if row.get('text_sha256', text_sha) != text_sha:
            raise ValueError('Generic fitting text differs from its recorded hash')
        seen_ids.add(ident); seen_text.add(text_sha)
    return rows, {'dataset_sha256': digest(path),
                  'fit_manifest_sha256': digest(fit_manifest_path),
                  'protocol_sha256': digest(protocol_path),
                  'development_dataset_sha256': digest(validation_path),
                  'paragraphs': len(rows),
                  'distinct_articles': len({row['source_article'] for row in rows}),
                  'development_articles_disjoint': True,
                  'development_text_and_ids_disjoint': True,
                  'both_heldout_article_lists_disjoint': True,
                  'sealed_data_opened': False}


def source_contract(config, data_contract):
    model_path = Path(config['student_path'])
    model_files = {path.name: {'sha256': digest(path), 'bytes': path.stat().st_size}
                   for path in sorted(model_path.iterdir()) if path.is_file()}
    if not any(name.endswith('.safetensors') for name in model_files):
        raise RuntimeError('No local base-model safetensors found')
    names = ('capture_generic_anchors.py', 'runtime.py', 'common.py', 'experiment.json',
             'refinement_protocol.json', 'data/generic_manifest.json', 'data/generic_fit_manifest.json')
    code = {name: digest(ROOT / name) for name in names}
    return {'data': data_contract, 'code_sha256': code,
            'model_path': str(model_path), 'model_revision': config['student_revision'],
            'base_model_files': model_files,
            'capture': {'layer': LAYER, 'position': 'actual MLP input',
                        'max_tokens_per_paragraph': MAX_TOKENS,
                        'maximum_rows': MAX_ROWS, 'chat_template': False,
                        'add_special_tokens': False, 'use_cache': False,
                        'sampling': 'Uniform integer linspace across concatenated paragraph token positions'}}


def parameter_hashes(runtime):
    """Hash every distinct named parameter without keeping another model copy."""
    hashes = {}
    for name, parameter in runtime.model.named_parameters():
        raw = parameter.detach().cpu().contiguous().view(runtime.torch.uint8).numpy()
        hashes[name] = {'shape': list(parameter.shape), 'dtype': str(parameter.dtype),
                        'sha256': hashlib.sha256(memoryview(raw)).hexdigest()}
    if not hashes:
        raise RuntimeError('No model parameters to verify')
    return hashes


def capture():
    from runtime import Runtime
    rows, data_contract = checked_dataset()
    config = read_json(ROOT / 'experiment.json')
    contract = source_contract(config, data_contract)
    receipt_path = ROOT / 'runs' / 'generic_fit_anchors.json'
    output_path = ROOT / 'runs' / 'generic_fit_anchors.npz'
    if receipt_path.exists():
        old = read_json(receipt_path)
        if (not old.get('complete') or old['input_contract'] != contract
                or digest(output_path) != old['artifact_sha256']):
            raise RuntimeError('Existing generic anchors do not match this capture contract')
        stored = load_npz(output_path)
        if stored['X'].shape != tuple(old['shape']) or not np.isfinite(stored['X']).all():
            raise RuntimeError('Existing generic anchor matrix is invalid')
        announce(stage='generic_fit_anchors_verified_existing', shape=old['shape'])
        return old
    started = time.monotonic()
    runtime = Runtime(config['student_path'], layers=())
    hook = None
    try:
        if LAYER >= len(runtime.blocks):
            raise RuntimeError('Registered MLP layer is outside the model')
        before = parameter_hashes(runtime)
        encoded_rows = []
        lengths = []
        for row in rows:
            encoded = runtime.tokenizer(row['text'], return_tensors='pt', truncation=True,
                                         max_length=MAX_TOKENS, add_special_tokens=False)
            ids = encoded['input_ids']
            if ids.ndim != 2 or ids.shape[0] != 1 or not 2 <= ids.shape[1] <= MAX_TOKENS:
                raise ValueError('Fit paragraph must tokenize to 2–256 raw tokens')
            encoded_rows.append(ids)
            lengths.append(int(ids.shape[1]))
        positions = row_positions(lengths)
        mlp = runtime.blocks[LAYER].mlp
        original_hook_ids = set(mlp._forward_pre_hooks)
        if original_hook_ids:
            raise RuntimeError('Unexpected preexisting MLP input hooks')
        width = int(mlp.gate_proj.weight.shape[1])
        arrays = []; paragraph_indexes = []; token_positions = []; metadata = []
        for index, (row, ids, selected_positions) in enumerate(zip(rows, encoded_rows, positions)):
            token_count = int(ids.shape[1])
            entry = {'id': row['id'], 'source_article': row['source_article'],
                     'tokens': token_count, 'selected_rows': len(selected_positions),
                     'selected_token_positions': selected_positions.tolist(),
                     'input_ids_sha256': hashlib.sha256(ids.numpy().tobytes()).hexdigest()}
            if len(selected_positions):
                state = {'calls': 0, 'X': None}

                def observe(_module, args):
                    state['calls'] += 1
                    if state['calls'] != 1:
                        raise RuntimeError('MLP input hook executed more than once for a paragraph')
                    hidden = args[0]
                    if tuple(hidden.shape) != (1, token_count, width):
                        raise RuntimeError('MLP input shape differs from the raw paragraph')
                    chosen = runtime.torch.as_tensor(selected_positions, dtype=runtime.torch.long,
                                                     device=hidden.device)
                    retained = hidden[0].index_select(0, chosen).detach().float().cpu().numpy().copy()
                    if not np.isfinite(retained).all():
                        raise RuntimeError('Captured nonfinite raw-text MLP inputs')
                    state['X'] = retained

                hook = mlp.register_forward_pre_hook(observe)
                try:
                    with runtime.torch.inference_mode():
                        result = runtime.model(input_ids=ids.to(runtime.device),
                                               use_cache=False, logits_to_keep=1)
                    del result
                finally:
                    hook.remove()
                    hook = None
                if state['calls'] != 1 or state['X'] is None:
                    raise RuntimeError('Missing raw-text MLP input capture')
                if set(mlp._forward_pre_hooks) != original_hook_ids:
                    raise RuntimeError('MLP capture hook was not fully removed')
                arrays.append(state['X'])
                paragraph_indexes.extend([index] * len(selected_positions))
                token_positions.extend(selected_positions.tolist())
            metadata.append(entry)
            if (index + 1) % 16 == 0 or index + 1 == len(rows):
                announce(stage='generic_fit_anchor_capture', paragraphs=index + 1,
                         total_paragraphs=len(rows), selected_rows=len(token_positions))
        matrix = np.concatenate(arrays, axis=0).astype(np.float32, copy=False)
        if matrix.shape != (min(sum(lengths), MAX_ROWS), width) or not np.isfinite(matrix).all():
            raise RuntimeError('Invalid final generic anchor matrix')
        after = parameter_hashes(runtime)
        if before != after:
            raise RuntimeError('Model parameters changed during read-only anchor capture')
        if set(mlp._forward_pre_hooks) != original_hook_ids:
            raise RuntimeError('Capture hook leaked')
        # Check immutable inputs again before publishing the complete artifact.
        current_rows, current_data_contract = checked_dataset()
        if len(current_rows) != len(rows) or source_contract(config, current_data_contract) != contract:
            raise RuntimeError('Capture inputs changed during execution')
        atomic_npz(output_path, X=matrix,
                   paragraph_index=np.asarray(paragraph_indexes, dtype=np.int32),
                   token_position=np.asarray(token_positions, dtype=np.int32))
        receipt = {'complete': True, 'input_contract': contract, 'artifact': str(output_path.relative_to(ROOT)),
                   'artifact_sha256': digest(output_path), 'shape': list(matrix.shape),
                   'dataset': 'data/generic_fit.jsonl', 'dataset_sha256': data_contract['dataset_sha256'],
                   'rows': len(matrix), 'model_weights_unchanged': True,
                   'dtype': str(matrix.dtype), 'finite': True, 'layer': LAYER,
                   'capture_site': 'Actual MLP forward input after post-attention normalization',
                   'available_token_rows': sum(lengths), 'selected_token_rows': len(matrix),
                   'paragraphs': metadata, 'maximum_rows': MAX_ROWS,
                   'max_tokens_per_paragraph': MAX_TOKENS,
                   'parameter_hashes_before': before, 'parameter_hashes_after_sha256': canonical_hash(after),
                   'parameters_unchanged': True, 'base_files_unchanged': True,
                   'hooks_removed': True, 'runtime': runtime.metadata,
                   'teacher_loaded': False, 'generation_used': False,
                   'chat_template_used': False, 'sealed_data_opened': False,
                   'seconds': time.monotonic() - started}
        atomic_json(receipt_path, receipt)
        announce(stage='generic_fit_anchors_complete', shape=receipt['shape'],
                 parameters_unchanged=True, hooks_removed=True)
        return receipt
    finally:
        if hook is not None:
            hook.remove()
        runtime.close()


def self_test():
    import unittest

    class SamplingTests(unittest.TestCase):
        def test_cap_keeps_order_and_spans_paragraphs(self):
            result = row_positions([256] * 64)
            combined = np.concatenate([row + i * 256 for i, row in enumerate(result)])
            self.assertEqual(len(combined), 8192)
            self.assertEqual(combined[0], 0)
            self.assertEqual(combined[-1], 16383)
            self.assertTrue(np.all(np.diff(combined) > 0))
            self.assertTrue(all(len(row) == 128 for row in result))
            self.assertTrue(all(np.array_equal(a, b) for a, b in zip(result, row_positions([256] * 64))))

        def test_small_input_keeps_every_token(self):
            result = row_positions([2, 7, 3])
            self.assertEqual([row.tolist() for row in result], [list(range(n)) for n in [2, 7, 3]])

        def test_invalid_lengths_rejected(self):
            for lengths in ([], [0, 4], [-1, 10], [[2, 3]]):
                with self.assertRaises(ValueError):
                    row_positions(lengths)

    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(SamplingTests))
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    self_test() if args.self_test else capture()
