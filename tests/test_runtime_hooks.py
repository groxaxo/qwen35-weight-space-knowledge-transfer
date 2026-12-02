"""CPU fake-model checks for causal site and hook lifetime (no torch required)."""
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime import _ForwardHooks


class Tensor:
    def __init__(self, value):
        self.value = np.asarray(value)
    @property
    def shape(self): return self.value.shape
    @property
    def ndim(self): return self.value.ndim
    @property
    def dtype(self): return self.value.dtype
    @property
    def device(self): return 'cpu'
    def __getitem__(self, key): return Tensor(self.value[key])
    def __setitem__(self, key, value): self.value[key] = value.value if isinstance(value, Tensor) else value
    def __add__(self, other): return Tensor(self.value + other.value)
    def __sub__(self, other): return Tensor(self.value - other.value)
    def detach(self): return self
    def float(self): return Tensor(self.value.astype(np.float32))
    def cpu(self): return self
    def numpy(self): return self.value
    def clone(self): return Tensor(self.value.copy())
    def to(self, dtype): return Tensor(self.value.astype(dtype))
    def all(self): return Tensor(self.value.all())
    def item(self): return self.value.item()


class Torch:
    float32 = np.float32
    @staticmethod
    def as_tensor(value, device=None, dtype=None): return Tensor(np.asarray(value, dtype=dtype))
    @staticmethod
    def isfinite(value): return Tensor(np.isfinite(value.value))


class Module:
    def __init__(self):
        self.pre, self.post = [], []
    def register_forward_hook(self, hook):
        self.post.append(hook)
        return SimpleNamespace(remove=lambda: self.post.remove(hook))
    def register_forward_pre_hook(self, hook):
        self.pre.append(hook)
        return SimpleNamespace(remove=lambda: self.pre.remove(hook))
    def before(self, tensor):
        for hook in list(self.pre): hook(self, (tensor,))
    def after(self, tensor):
        for hook in list(self.post):
            result = hook(self, (), tensor)
            if result is not None: tensor = result
        return tensor


class RuntimeHookTests(unittest.TestCase):
    def setUp(self):
        self.block = Module()
        self.block.mlp = Module()
        self.block.mlp.down_proj = Module()
        self.head = Module()
        self.rt = SimpleNamespace(torch=Torch, blocks=[self.block], layers=(0,),
                                  model=SimpleNamespace(lm_head=self.head))
        self.x = np.arange(12, dtype=np.float32).reshape(1, 4, 3)
        self.a = np.arange(20, dtype=np.float32).reshape(1, 4, 5)
        self.h = self.x * 3 + 100

    def run_prefill(self, container='tensor'):
        self.block.mlp.before(Tensor(self.x))
        self.block.mlp.down_proj.before(Tensor(self.a))
        original = Tensor(self.h)
        output = original if container == 'tensor' else (original, 'preserved') if container == 'tuple' else [original, 'preserved']
        changed = self.block.after(output)
        self.head.after(Tensor(np.array([[[2., 3., 5., 7.]]])))
        return original, changed

    def assert_removed(self):
        for module in (self.block, self.block.mlp, self.block.mlp.down_proj, self.head):
            self.assertEqual(module.pre, [])
            self.assertEqual(module.post, [])

    def test_final_and_subject_captures_are_distinct_and_prefill_only(self):
        with _ForwardHooks(self.rt, 4, 1, [0, 2], True, None, True) as session:
            self.run_prefill()
            # Generation's later one-token passes must not overwrite prefill.
            self.block.mlp.before(Tensor(np.full((1, 1, 3), -999.)))
            self.block.mlp.down_proj.before(Tensor(np.full((1, 1, 5), -999.)))
            self.block.after(Tensor(np.full((1, 1, 3), -999.)))
            self.head.after(Tensor(np.array([[[99., 99., 99., 99.]]])))
        session.validate()
        np.testing.assert_array_equal(session.states['h0'], self.h[0, 3])
        np.testing.assert_array_equal(session.states['hs0'], self.h[0, 1])
        np.testing.assert_array_equal(session.states['x0'], self.x[0, 3])
        np.testing.assert_array_equal(session.states['xs0'], self.x[0, 1])
        np.testing.assert_array_equal(session.states['a0'], self.a[0, 3])
        np.testing.assert_array_equal(session.states['as0'], self.a[0, 1])
        np.testing.assert_array_equal(session.states['anchors_x0'], self.x[0, [0, 2]])
        np.testing.assert_array_equal(session.logits, [2., 3., 5., 7.])
        self.assert_removed()

    def test_intervention_preserves_other_tokens_and_container_and_original(self):
        for position, index in [('final', 3), ('subject', 1)]:
            for container in ['tensor', 'tuple', 'list']:
                with self.subTest(position=position, container=container):
                    intervention = {'layer': 0, 'position': position, 'mode': 'add',
                                    'value': np.array([7., -4., 2.], dtype=np.float32)}
                    with _ForwardHooks(self.rt, 4, 1, [0, 2], True, intervention) as session:
                        original, changed = self.run_prefill(container)
                        decoded = self.block.after(Tensor(np.ones((1, 1, 3), dtype=np.float32)))
                    session.validate()
                    actual = changed if container == 'tensor' else changed[0]
                    expected = self.h.copy()
                    expected[0, index] += intervention['value']
                    np.testing.assert_array_equal(actual.value, expected)
                    np.testing.assert_array_equal(original.value, self.h)
                    np.testing.assert_array_equal(decoded.value, np.ones((1, 1, 3)))
                    if container != 'tensor':
                        self.assertEqual(changed[1], 'preserved')
                        self.assertEqual(type(changed), tuple if container == 'tuple' else list)
                    self.assertEqual(session.fired, 1)
                    self.assert_removed()

    def test_replacement_and_capture_observe_emitted_state(self):
        value = np.array([10., 20., 30.], dtype=np.float32)
        with _ForwardHooks(self.rt, 4, 1, [], True,
                           {'layer': 0, 'position': 'final', 'mode': 'replace', 'value': value}) as session:
            self.run_prefill()
        session.validate()
        np.testing.assert_array_equal(session.states['h0'], value)
        np.testing.assert_array_equal(session.states['pre_h0'], self.h[0, 3])
        self.assertEqual(session.states['anchors_x0'].shape, (0, 3))
        self.assert_removed()

    def test_wrong_prefill_shape_fails_and_removes_all_hooks(self):
        with self.assertRaisesRegex(RuntimeError, 'expected prefill shape'):
            with _ForwardHooks(self.rt, 4, 1, [], False,
                               {'layer': 0, 'position': 'final', 'mode': 'add', 'value': np.zeros(3)}):
                self.block.after(Tensor(np.ones((1, 1, 3))))
        self.assert_removed()

    def test_missing_execution_rejected_and_generation_exception_cleanup(self):
        with _ForwardHooks(self.rt, 4, 1, [], False,
                           {'layer': 0, 'position': 'final', 'mode': 'add', 'value': np.zeros(3)}) as session:
            pass
        with self.assertRaisesRegex(RuntimeError, 'exactly once'):
            session.validate()
        self.assert_removed()
        with self.assertRaisesRegex(ValueError, 'simulated generation failure'):
            with _ForwardHooks(self.rt, 4, 1, [], True, None, True):
                self.run_prefill()
                raise ValueError('simulated generation failure')
        self.assert_removed()


if __name__ == '__main__':
    unittest.main()
