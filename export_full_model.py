#!/usr/bin/env python3
"""Optional exact-byte export in the official multimodal Qwen file format.

--build is CPU-only: copy the official checkpoint, change only the selected
language MLP matrices, and verify every serialized tensor. --replay loads the
result with Qwen3_5ForConditionalGeneration in a fresh GPU process and compares
the frozen text test. No teacher, editing hooks, or support context is used.

Preserving vision tensors is a serialization guarantee, not an image-task
accuracy claim. The text decoder changed, so image behavior still needs testing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import time

import numpy as np

from common import ROOT, announce, atomic_json, digest, load_npz, read_json
from fit_memories import memory_hash


OUTPUT = ROOT / 'exports' / 'qwen35_08b_revised_full'
PARTS = {'gate_proj': ('gate_rows', False),
         'up_proj': ('up_rows', False),
         'down_proj': ('down_columns', True)}
DTYPE_BYTES = {'BOOL': 1, 'U8': 1, 'I8': 1, 'I16': 2, 'U16': 2,
               'I32': 4, 'U32': 4, 'I64': 8, 'U64': 8,
               'F16': 2, 'BF16': 2, 'F32': 4, 'F64': 8,
               'F8_E4M3': 1, 'F8_E5M2': 1, 'F8_E4M3FN': 1}


def tensor_name(layer, part):
    return f'model.language_model.layers.{int(layer)}.mlp.{part}.weight'


def inventory(directory):
    """Validate and inventory safetensors without loading a neural network."""
    directory = Path(directory)
    tensors = {}
    shards = {}
    for path in sorted(directory.glob('*.safetensors')):
        with path.open('rb') as stream:
            prefix = stream.read(8)
            if len(prefix) != 8:
                raise RuntimeError(f'Truncated safetensors prefix: {path}')
            size = struct.unpack('<Q', prefix)[0]
            if size > 100_000_000 or size + 8 > path.stat().st_size:
                raise RuntimeError(f'Invalid safetensors header length: {path}')
            raw = stream.read(size)
            header = json.loads(raw)
        data_start = size + 8
        entries = []
        for name, item in header.items():
            if name == '__metadata__':
                continue
            if name in tensors:
                raise RuntimeError(f'Duplicate tensor: {name}')
            shape = item['shape']; dtype = item['dtype']; offsets = item['data_offsets']
            if (dtype not in DTYPE_BYTES or not isinstance(shape, list)
                    or any(not isinstance(x, int) or x < 0 for x in shape)
                    or len(offsets) != 2
                    or any(not isinstance(x, int) or x < 0 for x in offsets)):
                raise RuntimeError(f'Invalid tensor metadata: {name}')
            begin, end = offsets
            if (end < begin or end + data_start > path.stat().st_size
                    or end - begin != math.prod(shape) * DTYPE_BYTES[dtype]):
                raise RuntimeError(f'Invalid tensor byte range: {name}')
            tensors[name] = {'file': path.name, 'dtype': dtype, 'shape': shape,
                             'offset': begin + data_start, 'bytes': end - begin}
            entries.append((begin, end, name))
        ordered = sorted(entries)
        cursor = 0
        for begin, end, name in ordered:
            if begin != cursor:
                raise RuntimeError(f'Overlapping or non-contiguous tensor payload: {name}')
            cursor = end
        if data_start + cursor != path.stat().st_size:
            raise RuntimeError(f'Trailing or missing shard bytes: {path}')
        shards[path.name] = {'header_sha256': hashlib.sha256(prefix + raw).hexdigest(),
                             'bytes': path.stat().st_size, 'tensor_count': len(entries)}
    if not tensors:
        raise RuntimeError('No checkpoint tensors found')
    indexes = list(directory.glob('*.safetensors.index.json'))
    if len(indexes) > 1:
        raise RuntimeError('Ambiguous safetensors index')
    if indexes:
        mapping = read_json(indexes[0])['weight_map']
        if mapping != {name: info['file'] for name, info in tensors.items()}:
            raise RuntimeError('Safetensors index differs from actual serialized tensors')
    return tensors, shards


def tensor_bytes(directory, info):
    with (Path(directory) / info['file']).open('rb') as stream:
        stream.seek(info['offset'])
        result = stream.read(info['bytes'])
    if len(result) != info['bytes']:
        raise RuntimeError('Truncated tensor payload')
    return result


def tensor_digest(directory, info):
    result = hashlib.sha256()
    remaining = info['bytes']
    with (Path(directory) / info['file']).open('rb') as stream:
        stream.seek(info['offset'])
        while remaining:
            block = stream.read(min(4 << 20, remaining))
            if not block:
                raise RuntimeError('Truncated tensor payload')
            result.update(block)
            remaining -= len(block)
    return result.hexdigest()


def bf16_bytes(array):
    """IEEE round-to-nearest-even float32 to finite little-endian BF16 bits."""
    array = np.asarray(array, dtype='<f4')
    if not np.isfinite(array).all():
        raise ValueError('Nonfinite replacement values')
    bits = array.view('<u4')
    rounded = ((bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) >> 16).astype('<u2')
    if np.any((rounded & 0x7f80) == 0x7f80):
        raise ValueError('Replacement values overflow BF16')
    return rounded


def replacement_bytes(original, info, memory, part):
    """Construct the full expected matrix; untouched rows/columns stay exact."""
    if info['dtype'] != 'BF16' or len(info['shape']) != 2:
        raise RuntimeError('Only the registered BF16 MLP format is supported')
    units = np.asarray(memory['units'])
    if (units.ndim != 1 or not len(units)
            or not np.issubdtype(units.dtype, np.integer)
            or len(np.unique(units)) != len(units)):
        raise ValueError('Memory units must be distinct integers')
    key, columns = PARTS[part]
    matrix = np.frombuffer(original, dtype='<u2').reshape(info['shape']).copy()
    limit = matrix.shape[1] if columns else matrix.shape[0]
    if np.any(units < 0) or np.any(units >= limit):
        raise ValueError('Memory unit outside matrix')
    values = bf16_bytes(memory[key])
    required = (matrix.shape[0], len(units)) if columns else (len(units), matrix.shape[1])
    if values.shape != required:
        raise ValueError(f'Wrong replacement shape: {key}')
    before = matrix[:, units].copy() if columns else matrix[units, :].copy()
    if columns:
        matrix[:, units] = values
    else:
        matrix[units, :] = values
    return matrix.tobytes(), {'selected_elements': int(values.size),
                              'changed_elements': int(np.count_nonzero(before != values))}


def frozen_selection():
    from evaluate import verify_contract
    path = ROOT / 'runs' / 'selection.json'
    selection = read_json(path)
    sha = digest(path)
    if (not selection.get('complete') or not selection.get('selection_eligible')
            or read_json(ROOT / 'runs' / 'selection_hash.json')['selection_sha256'] != sha):
        raise RuntimeError('No verified eligible frozen selection')
    verify_contract(selection['contract'])
    if digest(ROOT / 'runs' / 'validation_results.json') != selection['validation_results_sha256']:
        raise RuntimeError('Validation result changed after freezing')
    spec = selection['selected']
    if digest(ROOT / spec['artifact']) != spec['artifact_sha256']:
        raise RuntimeError('Selected memory artifact changed')
    memory = load_npz(ROOT / spec['artifact'])
    if memory_hash(memory) != spec['memory_sha256']:
        raise RuntimeError('Selected memory values changed')
    return selection, spec, memory, sha


def verify_export_files(receipt):
    if not receipt.get('complete') or receipt['script_sha256'] != digest(Path(__file__)):
        raise RuntimeError('Incomplete export or changed export program')
    output = Path(receipt['path'])
    for name, item in receipt['files'].items():
        if digest(output / name) != item['sha256']:
            raise RuntimeError(f'Full export changed: {name}')
    return output


def build():
    """CPU-only copy and byte-patch; never initializes CUDA or loads a model."""
    selection, spec, memory, selection_sha = frozen_selection()
    config = read_json(ROOT / 'experiment.json')
    source = Path(config['student_path'])
    output = OUTPUT
    receipt_path = ROOT / 'runs' / 'full_export.json'
    if receipt_path.exists():
        old = read_json(receipt_path)
        if old['selection_sha256'] != selection_sha:
            raise RuntimeError('Existing full export belongs to another selection')
        verify_export_files(old)
        announce(stage='full_export_verified_existing', path=str(output))
        return old
    if output.resolve() == source.resolve() or source.resolve() in output.resolve().parents:
        raise RuntimeError('Full export must not overwrite or reside inside the source model')
    if output.exists() and any(output.iterdir()):
        raise RuntimeError('Unverified existing full export; inspect before retry')
    start = time.monotonic()
    tensors, shards = inventory(source)
    source_files = {path.name: {'sha256': digest(path), 'bytes': path.stat().st_size}
                    for path in sorted(source.iterdir()) if path.is_file()}
    assets_path = ROOT / 'official_processor_assets'
    assets = read_json(assets_path / 'manifest.json')
    if assets['repo'] != 'Qwen/Qwen3.5-0.8B' or assets['revision'] != config['student_revision']:
        raise RuntimeError('Processor assets belong to another official model revision')
    for name, item in assets['files'].items():
        if Path(name).name != name or digest(assets_path / name) != item['sha256']:
            raise RuntimeError(f'Invalid processor asset: {name}')
    output.mkdir(parents=True, exist_ok=True)
    for name in source_files:
        shutil.copyfile(source / name, output / name)
    asset_receipt = {}
    for name, item in assets['files'].items():
        if (output / name).exists() and digest(output / name) != item['sha256']:
            raise RuntimeError('Processor asset conflicts with a source file')
        if not (output / name).exists():
            shutil.copyfile(assets_path / name, output / name)
        asset_receipt[name] = item
    layer = int(spec['layer'])
    patches = {}
    for part in PARTS:
        name = tensor_name(layer, part)
        info = tensors[name]
        expected, counts = replacement_bytes(tensor_bytes(source, info), info, memory, part)
        actual_sha = hashlib.sha256(expected).hexdigest()
        if actual_sha != selection['arms']['selected']['actual_weight_sha256'][str(layer)][part]:
            raise RuntimeError(f'CPU replacement differs from frozen actual BF16 matrix: {name}')
        with (output / info['file']).open('r+b') as stream:
            stream.seek(info['offset'])
            written = stream.write(expected)
            if written != len(expected):
                raise RuntimeError('Incomplete replacement write')
            stream.flush()
            __import__('os').fsync(stream.fileno())
        patches[name] = dict(counts, sha256=actual_sha)
    new_tensors, new_shards = inventory(output)
    if tensors != new_tensors or shards != new_shards:
        raise RuntimeError('Tensor inventory/header changed during patching')
    verified = {}
    vision_count = 0
    vision_parameters = 0
    for name, info in tensors.items():
        before = tensor_digest(source, info)
        after = tensor_digest(output, info)
        required = patches[name]['sha256'] if name in patches else before
        if after != required:
            raise RuntimeError(f'Full checkpoint tensor verification failed: {name}')
        if name.startswith('model.visual.'):
            vision_count += 1
            vision_parameters += math.prod(info['shape'])
        verified[name] = dict(info, original_sha256=before, exported_sha256=after,
                              edited=name in patches)
    if vision_count == 0:
        raise RuntimeError('Official full checkpoint has no preserved vision tensors')
    # The selection hashes cover every candidate layer, including unedited ones.
    for layer_string, parts in selection['arms']['selected']['actual_weight_sha256'].items():
        for part, expected_sha in parts.items():
            if verified[tensor_name(layer_string, part)]['exported_sha256'] != expected_sha:
                raise RuntimeError('An exported candidate layer differs from the frozen model')
    for name, info in source_files.items():
        if digest(source / name) != info['sha256']:
            raise RuntimeError(f'Original model changed during export: {name}')
        if not name.endswith('.safetensors') and digest(output / name) != info['sha256']:
            raise RuntimeError(f'Original model support file was modified: {name}')
    files = {path.name: {'sha256': digest(path), 'bytes': path.stat().st_size}
             for path in sorted(output.iterdir()) if path.is_file()}
    receipt = {'complete': True, 'path': str(output), 'selection_sha256': selection_sha,
               'script_sha256': digest(Path(__file__)), 'base_model_revision': config['student_revision'],
               'selected_memory_sha256': spec['memory_sha256'],
               'architecture': 'Qwen3_5ForConditionalGeneration', 'cpu_only_build': True,
               'source_path': str(source), 'source_files': source_files,
               'source_files_unchanged': True, 'processor_assets': asset_receipt,
               'tensor_count': len(tensors), 'edited_tensor_count': len(patches),
               'all_tensor_bytes_verified': True, 'all_untouched_tensors_exact': True,
               'original_safetensors_headers_preserved': True,
               'vision_tensor_count': vision_count, 'vision_parameters_preserved': vision_parameters,
               'original_config_tokenizer_and_index_preserved': True,
               'patches': patches, 'tensor_inventory': verified, 'files': files,
               'total_bytes': sum(item['bytes'] for item in files.values()),
               'seconds': time.monotonic() - start,
               'teacher_required_at_inference': False, 'runtime_edit_hooks_required': False,
               'reference_context_required': False, 'image_accuracy_tested': False,
               'scope': 'Exact preservation of official multimodal serialization except selected language MLP edits; text replay is separate. Unchanged vision weights do not establish unchanged image-task accuracy.'}
    atomic_json(output / 'experiment_manifest.json', receipt)
    atomic_json(receipt_path, receipt)
    announce(stage='full_export_complete', path=str(output), tensors=len(tensors),
             edited_tensors=len(patches), vision_tensors_preserved=vision_count,
             bytes=receipt['total_bytes'])
    return receipt


def torch_tensor_hash(tensor):
    import torch
    return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def replay():
    """Ordinary full-model generation, independently of the editing Runtime."""
    import torch
    import transformers
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    from evaluate import build_cases, prepare_test
    from scoring import score_answer
    if not (ROOT / 'runs' / 'test_results.json').exists():
        raise RuntimeError('Complete the frozen final test before full-model replay')
    original = read_json(ROOT / 'runs' / 'test_results.json')
    if not original.get('complete'):
        raise RuntimeError('Final test is incomplete')
    frozen = prepare_test()
    receipt = read_json(ROOT / 'runs' / 'full_export.json')
    selection_sha = digest(ROOT / 'runs' / 'selection.json')
    if original['selection_sha256'] != selection_sha or receipt['selection_sha256'] != selection_sha:
        raise RuntimeError('Full-model replay artifacts belong to different selections')
    path = verify_export_files(receipt)
    cases = build_cases('test', frozen['selected_edit_ids'])
    if [case['case_id'] for case in cases] != original['case_order']:
        raise RuntimeError('Frozen replay case order changed')
    expected = {row['case_id']: row for row in original['arms']['selected']['predictions']}
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Full-model replay requires the registered CUDA BF16 runtime')
    torch.set_num_threads(4)
    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True,
                                              trust_remote_code=False, use_fast=True)
    started = time.monotonic()
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16,
        device_map={'': 'cuda:0'}, attn_implementation='eager').eval().requires_grad_(False)
    rows = []
    try:
        if any(parameter.device.type != 'cuda' for parameter in model.parameters()):
            raise RuntimeError('Unexpected offloaded full-model parameter')
        blocks = model.model.language_model.layers
        hashes = {str(layer): {part: torch_tensor_hash(getattr(blocks[int(layer)].mlp, part).weight)
                               for part in PARTS} for layer in frozen['modified_layers']}
        if hashes != frozen['arms']['selected']['actual_weight_sha256']:
            raise RuntimeError('Loaded full-model MLP weights differ from frozen selection')
        for i, case in enumerate(cases):
            prompt = case['variant']['completion']['prompt']
            rendered = tokenizer.apply_chat_template(
                [{'role': 'user', 'content': prompt}], tokenize=False,
                add_generation_prompt=True, enable_thinking=False)
            encoded = tokenizer(rendered, add_special_tokens=False, return_tensors='pt')
            encoded = {key: value.to('cuda:0') for key, value in encoded.items()}
            length = int(encoded['input_ids'].shape[1])
            if length > 512:
                raise RuntimeError('Replay prompt exceeds frozen token bound')
            with torch.inference_mode():
                generated = model.generate(**encoded, max_new_tokens=32, do_sample=False,
                    num_beams=1, use_cache=True, logits_to_keep=1,
                    pad_token_id=(tokenizer.pad_token_id if tokenizer.pad_token_id is not None
                                  else tokenizer.eos_token_id))
            prediction = tokenizer.decode(generated[0, length:], skip_special_tokens=True).strip()
            detail = score_answer(prediction, case['answers'], case['competitors'])
            prior = expected[case['case_id']]
            rows.append({'case_id': case['case_id'], 'prediction': prediction,
                         'score_detail': detail, 'correct': detail['correct'],
                         'expected_prediction': prior['prediction'],
                         'identical': prediction == prior['prediction'] and detail == prior['score_detail']})
            if (i + 1) % 20 == 0 or i + 1 == len(cases):
                announce(stage='full_model_replay', completed=i + 1, total=len(cases),
                         all_identical=all(row['identical'] for row in rows))
        same = all(row['identical'] for row in rows)
        result = {'complete': True, 'all_predictions_identical': same, 'case_count': len(cases),
                  'matches': sum(row['identical'] for row in rows), 'rows': rows,
                  'selection_sha256': selection_sha,
                  'test_results_sha256': digest(ROOT / 'runs' / 'test_results.json'),
                  'full_export_sha256': digest(ROOT / 'runs' / 'full_export.json'),
                  'script_sha256': digest(Path(__file__)), 'loaded_actual_weight_sha256': hashes,
                  'runtime': {'class': type(model).__name__, 'torch': torch.__version__,
                              'transformers': transformers.__version__, 'dtype': 'bfloat16',
                              'parameter_count': sum(parameter.numel() for parameter in model.parameters())},
                  'teacher_loaded': False, 'runtime_edit_hooks': False, 'reference_context_used': False,
                  'image_accuracy_tested': False, 'seconds': time.monotonic() - started,
                  'scope': 'Full-class serialization replay on the same frozen text test, not a new independent accuracy evaluation or an image benchmark.'}
        atomic_json(ROOT / 'runs' / 'full_export_replay.json', result)
        announce(stage='full_model_replay_complete', identical=same,
                 matches=result['matches'], total=len(cases))
        if not same:
            raise RuntimeError('Official full-class export differs from the frozen text outputs')
        return result
    finally:
        blocks = None
        model = None
        __import__('gc').collect()
        torch.cuda.empty_cache()


def self_test():
    """Small CPU tests of binary layout, exact preservation, and patch orientation."""
    import tempfile
    import unittest

    class BytePatchTests(unittest.TestCase):
        def setUp(self):
            self.temporary = tempfile.TemporaryDirectory()
            self.root = Path(self.temporary.name)
            self.source = self.root / 'source'; self.source.mkdir()
            self.output = self.root / 'output'; self.output.mkdir()
            values = {
                tensor_name(1, 'gate_proj'): np.arange(12, dtype='<u2').reshape(4, 3),
                tensor_name(1, 'up_proj'): np.arange(12, 24, dtype='<u2').reshape(4, 3),
                tensor_name(1, 'down_proj'): np.arange(24, 36, dtype='<u2').reshape(3, 4),
                'model.visual.fake.weight': np.arange(20, dtype='<u2').reshape(5, 4)}
            header = {}; payload = bytearray()
            for name, value in values.items():
                start = len(payload); payload.extend(value.tobytes())
                header[name] = {'dtype': 'BF16', 'shape': list(value.shape),
                                'data_offsets': [start, len(payload)]}
            raw = json.dumps(header).encode(); raw += b' ' * (-len(raw) % 8)
            name = 'model.safetensors'
            (self.source / name).write_bytes(struct.pack('<Q', len(raw)) + raw + payload)
            shutil.copyfile(self.source / name, self.output / name)
            self.values = values
            self.memory = {'units': np.array([1, 3]),
                           'gate_rows': np.arange(6, dtype=np.float32).reshape(2, 3) + 1,
                           'up_rows': np.arange(6, dtype=np.float32).reshape(2, 3) + 10,
                           'down_columns': np.arange(6, dtype=np.float32).reshape(3, 2) + 20}

        def tearDown(self):
            self.temporary.cleanup()

        def test_exact_layout_and_rows_columns(self):
            tensors, shards = inventory(self.source)
            for part, (key, columns) in PARTS.items():
                name = tensor_name(1, part); info = tensors[name]
                original = tensor_bytes(self.source, info)
                patch, counts = replacement_bytes(original, info, self.memory, part)
                with (self.output / info['file']).open('r+b') as stream:
                    stream.seek(info['offset']); stream.write(patch)
                actual = np.frombuffer(patch, '<u2').reshape(info['shape'])
                original_array = self.values[name]
                units = self.memory['units']
                untouched = [0, 2]
                np.testing.assert_array_equal(actual[:, units] if columns else actual[units, :],
                                              bf16_bytes(self.memory[key]))
                np.testing.assert_array_equal(actual[:, untouched] if columns else actual[untouched, :],
                                              original_array[:, untouched] if columns else original_array[untouched, :])
                self.assertEqual(counts['selected_elements'], 6)
            self.assertEqual(inventory(self.output), (tensors, shards))
            vision = tensors['model.visual.fake.weight']
            self.assertEqual(tensor_digest(self.source, vision), tensor_digest(self.output, vision))

        def test_bf16_rounding_and_rejection(self):
            bits = np.array([0x3f808000, 0x3f818000, 0xbf808000, 0xbf818000], dtype='<u4')
            np.testing.assert_array_equal(bf16_bytes(bits.view('<f4')),
                                          np.array([0x3f80, 0x3f82, 0xbf80, 0xbf82], dtype='<u2'))
            with self.assertRaises(ValueError):
                bf16_bytes([float('inf')])
            with self.assertRaises(ValueError):
                bf16_bytes([np.finfo(np.float32).max])

        def test_invalid_units_do_not_construct_patch(self):
            tensors, _ = inventory(self.source)
            info = tensors[tensor_name(1, 'gate_proj')]
            for units in (np.array([1, 1]), np.array([-1, 2]), np.array([1.0, 2.0]), np.array([1, 4])):
                memory = dict(self.memory, units=units)
                with self.assertRaises(ValueError):
                    replacement_bytes(tensor_bytes(self.source, info), info, memory, 'gate_proj')

    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(BytePatchTests))
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--build', action='store_true')
    modes.add_argument('--replay', action='store_true')
    modes.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.build:
        build()
    elif args.replay:
        replay()
    else:
        self_test()
