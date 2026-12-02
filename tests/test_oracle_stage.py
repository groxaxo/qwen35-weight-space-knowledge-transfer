"""Training-oracle cache integrity, bounded selection and full-anchor lifetime."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import oracle_stage


class Tensor:
    def __init__(self, value): self.value = np.asarray(value)
    @property
    def shape(self): return self.value.shape
    @property
    def ndim(self): return self.value.ndim
    def __getitem__(self, index): return Tensor(self.value[index])
    def detach(self): return self
    def float(self): return Tensor(self.value.astype(np.float32))
    def cpu(self): return self
    def numpy(self): return self.value


class Module:
    def __init__(self): self.hooks = []
    def register_forward_pre_hook(self, hook):
        self.hooks.append(hook)
        return SimpleNamespace(remove=lambda: self.hooks.remove(hook))


class FakeRuntime:
    def __init__(self):
        self.calls = 0
        self.blocks = [SimpleNamespace(mlp=Module()) for _ in range(2)]
        self.fail = False
    def generate(self, record, variant, **kwargs):
        self.calls += 1
        if self.fail: raise RuntimeError('fake model failure')
        result = {'id': record['id'], 'variant': variant['id'],
                  'prediction': 'Paris', 'correct': True}
        if kwargs['capture']:
            result['states'] = {'h1': np.array([1., 2.]),
                                'x1': np.array([3., 4.])}
        return result
    def capture_only(self, record, variant, **kwargs):
        self.calls += 1
        for layer, block in enumerate(self.blocks):
            value = Tensor(np.arange(15).reshape(1, 5, 3) + layer*100)
            for hook in block.mlp.hooks: hook(block.mlp, (value,))
        if self.fail: raise RuntimeError('fake forward failure')
        return {'input_tokens': 5, 'id': record['id'], 'variant': variant['id'],
                'states': {'unused': np.zeros(2)}}


class OracleStageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.change = patch.object(oracle_stage, 'ROOT', self.root)
        self.change.start()
        self.config = {'generation_max_new_tokens': 32}
        self.cache = oracle_stage.OracleCache({'model': 'fixed', 'code': 'fixed'}, self.config)
        self.record = {'id': 'fact', 'subject': 'France'}
        self.variant = {'id': 'train_a', 'completion': {'answers': ['Paris']}}
        self.intervention = {'layer': 1, 'position': 'final', 'mode': 'add', 'value': np.ones(2)}
    def tearDown(self):
        self.change.stop()
        self.temp.cleanup()

    def test_generation_resume_and_state_integrity(self):
        runtime = FakeRuntime()
        a = self.cache.get(runtime, self.record, self.variant, self.intervention,
                           capture=True, tag='native')
        self.assertEqual(runtime.calls, 1)
        self.assertEqual(set(a['states']), {'h1'})
        b = self.cache.get(None, self.record, self.variant, self.intervention,
                           capture=True, tag='native')
        np.testing.assert_array_equal(a['states']['h1'], b['states']['h1'])
        state = next(self.cache.root.glob('*.npz'))
        state.write_bytes(state.read_bytes() + b'corruption')
        with self.assertRaisesRegex(RuntimeError, 'Corrupt oracle state'):
            self.cache.get(None, self.record, self.variant, self.intervention,
                           capture=True, tag='native')

    def test_vector_or_code_change_cannot_reuse_generation(self):
        runtime = FakeRuntime()
        self.cache.get(runtime, self.record, self.variant, self.intervention, tag='native')
        changed = dict(self.intervention, value=np.array([1., 2.]))
        with self.assertRaises(FileNotFoundError):
            self.cache.get(None, self.record, self.variant, changed, tag='native')
        new_cache = oracle_stage.OracleCache({'model': 'fixed', 'code': 'changed'}, self.config)
        with self.assertRaises(FileNotFoundError):
            new_cache.get(None, self.record, self.variant, self.intervention, tag='native')

    def test_failed_generation_never_writes_complete_receipt(self):
        runtime = FakeRuntime(); runtime.fail = True
        with self.assertRaisesRegex(RuntimeError, 'fake model failure'):
            self.cache.get(runtime, self.record, self.variant, self.intervention, tag='native')
        self.assertEqual(list(self.cache.root.glob('*.json')), [])

    def test_full_nonfinal_capture_and_cleanup_including_failure(self):
        runtime = FakeRuntime()
        result = self.cache.full_nonfinal(runtime, self.record, self.variant, [0, 1])
        expected = np.arange(15).reshape(5, 3)[:-1]
        np.testing.assert_array_equal(result['states']['nonfinal_x0'], expected)
        np.testing.assert_array_equal(result['states']['nonfinal_x1'], expected + 100)
        self.assertEqual(result['nonfinal_tokens'], 4)
        self.assertTrue(all(not b.mlp.hooks for b in runtime.blocks))
        self.cache.full_nonfinal(runtime, self.record, self.variant, [0, 1])
        self.assertEqual(runtime.calls, 1)
        runtime.fail = True
        with self.assertRaisesRegex(RuntimeError, 'fake forward failure'):
            self.cache.full_nonfinal(runtime, {'id': 'other'}, self.variant, [0, 1])
        self.assertTrue(all(not b.mlp.hooks for b in runtime.blocks))
        self.assertEqual(len(list(self.cache.root.glob('*.json'))), 1)

    def test_bounded_selection_has_matched_controls_and_actual_improvement(self):
        config = {'write_layers': [11, 15], 'oracle_doses': [1., 1.3], 'maximum_write_layers': 2}
        native = {(11, 1.): 4, (11, 1.3): 6, (15, 1.): 7, (15, 1.3): 6}
        hybrid = {(11, 1.): 7, (11, 1.3): 6, (15, 1.): 7, (15, 1.3): 7}
        changed = {p: hybrid[p] > native[p] for p in native}
        result = oracle_stage.choose_write_configs(config, native, hybrid, changed, 2, 8)
        self.assertEqual([(x['layer'], x['dose'], x['mode']) for x in result],
                         [(11, 1., 'native'), (11, 1., 'hybrid'), (15, 1., 'native')])
        self.assertEqual(result[1]['target_key'], 'hybrid_L11_d10')
        self.assertLessEqual(len(result)*3*2, 24)
        self.assertEqual(oracle_stage.choose_write_configs(config, native, hybrid, changed, 7, 8), [])

    def test_layer_diversity_survives_two_perfect_doses_at_one_site(self):
        config = {'write_layers': [11, 23], 'oracle_doses': [1., 1.3], 'maximum_write_layers': 2}
        native = {(11, 1.): 6, (11, 1.3): 7, (23, 1.): 8, (23, 1.3): 8}
        hybrid = native.copy()
        changed = {p: False for p in native}
        result = oracle_stage.choose_write_configs(config, native, hybrid, changed, 2, 8)
        self.assertEqual([(x['layer'], x['dose']) for x in result], [(23, 1.), (11, 1.3)])
        self.assertEqual(len({x['layer'] for x in result}), 2)
        config['maximum_write_layers'] = 1
        single = oracle_stage.choose_write_configs(config, native, hybrid, changed, 2, 8)
        self.assertEqual([(x['layer'], x['dose']) for x in single], [(23, 1.)])


if __name__ == '__main__': unittest.main()
