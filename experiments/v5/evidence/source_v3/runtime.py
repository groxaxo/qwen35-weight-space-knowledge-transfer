"""Text-only BF16 Qwen runtime for the revised transfer experiment.

The causal intervention site is explicit: final prompt token (WSP) or last
query-subject token (Plato). Captures use decoder BLOCK outputs, before the
model's final RMSNorm, and actual MLP/down-projection inputs. An intervention
fires on prefill exactly once; no hook remains after a call, including failures.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False,
                                         encoding='utf-8') as stream:
            temporary = stream.name
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _array(tensor):
    return tensor.detach().float().cpu().numpy().copy()


def _hidden(output):
    return output[0] if isinstance(output, (tuple, list)) else output


def _with_hidden(output, replacement):
    if isinstance(output, tuple):
        return (replacement,) + output[1:]
    if isinstance(output, list):
        return [replacement] + output[1:]
    return replacement


class _ForwardHooks:
    """One-call hook lifetime; factored out to permit CPU fake-model tests."""

    def __init__(self, runtime, length, subject, anchors, capture, intervention,
                 return_logits=False):
        self.rt = runtime
        self.length = int(length)
        self.subject = int(subject)
        self.anchors = list(anchors)
        self.capture = bool(capture)
        self.intervention = intervention
        self.return_logits = bool(return_logits)
        self.states = {}
        self.logits = None
        self.handles = []
        self.fired = 0
        self.observation = {}
        self.layers = set(runtime.layers if capture else ())
        if intervention is not None:
            if not isinstance(intervention, dict):
                raise ValueError('Intervention must be a dictionary')
            if set(intervention) != {'layer', 'position', 'value', 'mode'}:
                raise ValueError('Intervention requires exactly layer, position, value, mode')
            layer = intervention['layer']
            if isinstance(layer, bool) or not isinstance(layer, (int, np.integer)):
                raise ValueError('Intervention layer must be an integer')
            if not 0 <= layer < len(runtime.blocks):
                raise ValueError('Intervention layer is outside model')
            if intervention['position'] not in ('final', 'subject'):
                raise ValueError('Unknown intervention position')
            if intervention['mode'] not in ('add', 'replace'):
                raise ValueError('Unknown intervention mode')
            value = np.asarray(intervention['value'], dtype=np.float32)
            if value.ndim != 1 or not value.size or not np.isfinite(value).all():
                raise ValueError('Intervention value must be a finite nonempty vector')
            self.value = value.copy()
            self.layers.add(int(layer))
        if not (0 <= self.subject < self.length) or self.length < 1:
            raise ValueError('Invalid prompt or subject token index')
        if any(not 0 <= i < self.length for i in self.anchors):
            raise ValueError('Anchor token is outside prompt')

    def _prefill(self, hidden):
        return hidden.ndim == 3 and tuple(hidden.shape[:2]) == (1, self.length)

    def _block_hook(self, layer):
        def hook(_module, _args, output):
            hidden = _hidden(output)
            is_intervened = self.intervention is not None and layer == self.intervention['layer']
            if is_intervened and not self.fired:
                if not self._prefill(hidden) or hidden.shape[-1] != len(self.value):
                    raise RuntimeError('First intervention call is not the expected prefill shape')
                position = self.length - 1 if self.intervention['position'] == 'final' else self.subject
                value = self.rt.torch.as_tensor(self.value, device=hidden.device,
                                                dtype=self.rt.torch.float32)
                before = hidden[0, position].float()
                after = (before + value if self.intervention['mode'] == 'add' else value).to(hidden.dtype)
                if not self.rt.torch.isfinite(after).all().item():
                    raise RuntimeError('Intervention overflowed the model dtype')
                replacement = hidden.clone()
                replacement[0, position] = after
                actual_delta = _array(after.float() - before)
                self.observation = {
                    'layer': int(layer), 'position_kind': self.intervention['position'],
                    'token_position': position, 'mode': self.intervention['mode'],
                    'requested_value_norm': float(np.linalg.norm(self.value)),
                    'actual_delta_norm': float(np.linalg.norm(actual_delta)),
                    'original_state_norm': float(np.linalg.norm(_array(before))),
                    'calls': 1,
                }
                if self.capture and layer in self.rt.layers:
                    self.states[f'pre_h{layer}'] = _array(hidden[0, self.length - 1])
                    self.states[f'pre_hs{layer}'] = _array(hidden[0, self.subject])
                hidden = replacement
                output = _with_hidden(output, replacement)
                self.fired += 1
            if self.capture and layer in self.rt.layers and f'h{layer}' not in self.states:
                if not self._prefill(hidden):
                    raise RuntimeError('First block capture is not the expected prefill shape')
                self.states[f'h{layer}'] = _array(hidden[0, self.length - 1])
                self.states[f'hs{layer}'] = _array(hidden[0, self.subject])
            return output
        return hook

    def _input_hook(self, layer, kind):
        def hook(_module, args):
            key = f'{kind}{layer}'
            if key in self.states:
                return
            hidden = args[0]
            if not self._prefill(hidden):
                raise RuntimeError('First MLP capture is not the expected prefill shape')
            self.states[key] = _array(hidden[0, self.length - 1])
            self.states[f'{kind}s{layer}'] = _array(hidden[0, self.subject])
            if kind == 'x':
                self.states[f'anchors_x{layer}'] = (
                    _array(hidden[0, self.anchors]) if self.anchors
                    else np.empty((0, hidden.shape[-1]), dtype=np.float32)
                )
        return hook

    def _logit_hook(self, _module, _args, output):
        if self.logits is None:
            if output.ndim != 3 or output.shape[0] != 1:
                raise RuntimeError('Unexpected LM-head output shape')
            self.logits = _array(output[0, -1])

    def __enter__(self):
        try:
            for layer in sorted(self.layers):
                block = self.rt.blocks[layer]
                self.handles.append(block.register_forward_hook(self._block_hook(layer)))
                if self.capture and layer in self.rt.layers:
                    self.handles.append(block.mlp.register_forward_pre_hook(self._input_hook(layer, 'x')))
                    self.handles.append(block.mlp.down_proj.register_forward_pre_hook(self._input_hook(layer, 'a')))
            if self.return_logits:
                self.handles.append(self.rt.model.lm_head.register_forward_hook(self._logit_hook))
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, _type, _value, _traceback):
        for handle in reversed(self.handles):
            handle.remove()
        self.handles.clear()

    def validate(self):
        if self.intervention is not None and self.fired != 1:
            raise RuntimeError('Intervention did not execute exactly once')
        if self.capture:
            expected = {f'{kind}{layer}' for layer in self.rt.layers
                        for kind in ('h', 'hs', 'x', 'xs', 'a', 'as', 'anchors_x')}
            if not expected.issubset(self.states):
                raise RuntimeError(f'Incomplete capture: {sorted(expected - set(self.states))}')
            if any(not np.isfinite(x).all() for x in self.states.values()):
                raise RuntimeError('Captured nonfinite states')
        if self.return_logits and (self.logits is None or not np.isfinite(self.logits).all()):
            raise RuntimeError('Missing or nonfinite first-token logits')


class Runtime:
    def __init__(self, model_path, layers=()):
        import torch
        import transformers
        from transformers import AutoTokenizer, Qwen3_5ForCausalLM
        self.torch = torch
        self.model_path = str(model_path)
        self.layers = tuple(sorted(set(int(x) for x in layers)))
        torch.set_num_threads(4)
        torch.manual_seed(0)
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('The registered experiment requires CUDA BF16')
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=False, use_fast=True)
        if not self.tokenizer.is_fast:
            raise RuntimeError('Fast tokenizer offset mapping is required')
        started = time.monotonic()
        self.model = Qwen3_5ForCausalLM.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=False,
            dtype=torch.bfloat16, device_map={'': 'cuda:0'}, attn_implementation='eager',
        ).eval().requires_grad_(False)
        self.blocks = self.model.model.layers
        self.device = next(self.model.parameters()).device
        if any(not 0 <= layer < len(self.blocks) for layer in self.layers):
            raise ValueError('Capture layer is outside model')
        if any(parameter.device.type != 'cuda' for parameter in self.model.parameters()):
            raise RuntimeError('Unexpected CPU/offloaded parameter')
        self.metadata = {
            'model_path': self.model_path, 'class': type(self.model).__name__,
            'torch': torch.__version__, 'transformers': transformers.__version__,
            'dtype': 'bfloat16', 'device': str(self.device),
            'parameter_count': sum(p.numel() for p in self.model.parameters()),
            'layers': len(self.blocks), 'capture_layers': list(self.layers),
            'load_seconds': time.monotonic() - started,
            'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
            'text_only': True, 'gradients_enabled': False,
            'capture_site': 'decoder block output before final model normalization',
        }
        print(json.dumps({'runtime_loaded': self.metadata}), flush=True)

    def encode(self, record, variant, supported=False):
        item = variant['completion']
        text = item['support_prompt'] if supported else item['prompt']
        span = item['support_query_subject_span'] if supported else item['subject_span']
        if text[span[0]:span[1]] != record['subject']:
            raise ValueError(f"Wrong query-subject span for {record['id']}/{variant['id']}")
        rendered = self.tokenizer.apply_chat_template(
            [{'role': 'user', 'content': text}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        if rendered.count(text) != 1:
            raise ValueError('Cannot locate unique user content in chat template')
        shift = rendered.index(text)
        left, right = span[0] + shift, span[1] + shift
        encoded = self.tokenizer(rendered, add_special_tokens=False,
                                 return_offsets_mapping=True, return_tensors='pt')
        offsets = encoded.pop('offset_mapping')[0].tolist()
        positions = [i for i, (a, b) in enumerate(offsets) if a < right and b > left]
        if not positions:
            raise ValueError('Subject has no intersecting tokens')
        length = int(encoded['input_ids'].shape[1])
        if length > 512:
            raise ValueError(f'Prompt exceeds 512-token limit: {length}')
        subject = positions[-1]
        # Guard anchors cover format and surrounding user text, including the
        # assistant delimiter when present, but exclude subject and final token.
        eligible = [i for i, (a, b) in enumerate(offsets)
                    if i != length - 1 and i not in positions and b > a
                    and all(abs(i - p) > 1 for p in positions)]
        if eligible:
            indices = np.linspace(0, len(eligible) - 1, min(4, len(eligible)), dtype=int)
            anchors = sorted({eligible[int(i)] for i in indices})
        else:
            anchors = []
        info = {
            'input_tokens': length, 'query_subject_token': subject,
            'final_prompt_token': length - 1, 'anchor_tokens': anchors,
            'query_subject_character_span': [left, right],
            'supported': bool(supported),
            'prompt_sha256': hashlib.sha256(text.encode()).hexdigest(),
            'rendered_prompt_sha256': hashlib.sha256(rendered.encode()).hexdigest(),
        }
        return {key: value.to(self.device) for key, value in encoded.items()}, subject, anchors, info

    def generate(self, record, variant, supported=False, capture=False,
                 intervention=None, max_new_tokens=32, return_logits=False):
        from scoring import answer_correct
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
            raise ValueError('max_new_tokens must be a positive integer')
        encoded, subject, anchors, info = self.encode(record, variant, supported)
        started = time.monotonic()
        hooks = _ForwardHooks(self, info['input_tokens'], subject, anchors,
                              capture, intervention, return_logits)
        with hooks, self.torch.inference_mode():
            generated = self.model.generate(
                **encoded, max_new_tokens=max_new_tokens, do_sample=False,
                num_beams=1, use_cache=True, logits_to_keep=1,
                pad_token_id=(self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None
                              else self.tokenizer.eos_token_id))
        hooks.validate()
        output_ids = generated[0, info['input_tokens']:]
        prediction = self.tokenizer.decode(output_ids, skip_special_tokens=True).strip()
        item = variant['completion']
        result = dict(info, id=record['id'], variant=variant['id'], prediction=prediction,
                      correct=bool(answer_correct(prediction, item['answers'], item.get('competitors'))),
                      answer_token_count=int(output_ids.numel()), max_new_tokens=max_new_tokens,
                      seconds=time.monotonic() - started)
        if capture:
            result['states'] = hooks.states
        if return_logits:
            result['first_token_logits'] = hooks.logits
        if intervention is not None:
            result['intervention'] = hooks.observation
        return result

    def capture_only(self, record, variant, supported=False, intervention=None,
                     return_logits=False):
        """One prefill, with no generated answer; useful for calibration rows."""
        encoded, subject, anchors, info = self.encode(record, variant, supported)
        started = time.monotonic()
        hooks = _ForwardHooks(self, info['input_tokens'], subject, anchors,
                              True, intervention, return_logits)
        with hooks, self.torch.inference_mode():
            self.model(**encoded, use_cache=False, logits_to_keep=1)
        hooks.validate()
        result = dict(info, id=record['id'], variant=variant['id'], forward_only=True,
                      states=hooks.states, seconds=time.monotonic() - started)
        if return_logits:
            result['first_token_logits'] = hooks.logits
        if intervention is not None:
            result['intervention'] = hooks.observation
        return result

    def snapshot_weights(self, layers=None):
        """Independent CPU copies of all three MLP matrices for exact restore."""
        chosen = self.layers if layers is None else tuple(int(layer) for layer in layers)
        if not chosen:
            raise ValueError('Specify at least one layer to snapshot')
        return {layer: {name: getattr(self.blocks[layer].mlp, name).weight.detach().cpu().clone()
                        for name in ('gate_proj', 'up_proj', 'down_proj')} for layer in chosen}

    def restore_weights(self, snapshots):
        with self.torch.inference_mode():
            for layer, matrices in snapshots.items():
                if set(matrices) != {'gate_proj', 'up_proj', 'down_proj'}:
                    raise ValueError('Incomplete MLP snapshot')
                for name, original in matrices.items():
                    parameter = getattr(self.blocks[int(layer)].mlp, name).weight
                    if tuple(original.shape) != tuple(parameter.shape) or original.dtype != parameter.dtype:
                        raise ValueError('Snapshot shape or dtype differs from model')
                    parameter.copy_(original.to(parameter.device))
        return {str(layer): self.weight_hashes(int(layer)) for layer in snapshots}

    def weight_hashes(self, layer):
        return {name: self.tensor_hash(getattr(self.blocks[int(layer)].mlp, name).weight)
                for name in ('gate_proj', 'up_proj', 'down_proj')}

    def tensor_hash(self, tensor):
        raw = tensor.detach().cpu().contiguous().view(self.torch.uint8).numpy().tobytes()
        return hashlib.sha256(raw).hexdigest()

    def apply_memory(self, layer, memory):
        """Set exact keyed-unit parameters, measuring their realized BF16 values.

        Required keys: units[n], gate_rows[n,h], up_rows[n,h], and
        down_columns[h,n]. Additional metadata fields are ignored.
        """
        if not 0 <= int(layer) < len(self.blocks):
            raise ValueError('Memory layer is outside model')
        mlp = self.blocks[int(layer)].mlp
        raw_units = np.asarray(memory['units'])
        if (raw_units.ndim != 1 or not len(raw_units)
                or not np.issubdtype(raw_units.dtype, np.integer)
                or len(np.unique(raw_units)) != len(raw_units)):
            raise ValueError('Memory units must be distinct integers')
        width, hidden = mlp.gate_proj.weight.shape
        if np.any(raw_units < 0) or np.any(raw_units >= width):
            raise ValueError('Memory unit is outside MLP width')
        arrays = {name: np.asarray(memory[name], dtype=np.float32)
                  for name in ('gate_rows', 'up_rows', 'down_columns')}
        if (arrays['gate_rows'].shape != (len(raw_units), hidden)
                or arrays['up_rows'].shape != (len(raw_units), hidden)
                or arrays['down_columns'].shape != (hidden, len(raw_units))
                or any(not np.isfinite(array).all() for array in arrays.values())):
            raise ValueError('Invalid keyed memory shapes or nonfinite values')
        units = self.torch.as_tensor(raw_units, dtype=self.torch.long, device=self.device)
        parts = [('gate_proj', 'gate_rows', False), ('up_proj', 'up_rows', False),
                 ('down_proj', 'down_columns', True)]
        receipt = {'layer': int(layer), 'units': raw_units.tolist(), 'matrices': {}}
        converted = {}
        for name, array_name, _columns in parts:
            parameter = getattr(mlp, name).weight
            converted[name] = self.torch.as_tensor(arrays[array_name], device=parameter.device,
                                                    dtype=parameter.dtype)
            if not self.torch.isfinite(converted[name]).all().item():
                raise ValueError('Keyed values overflow BF16')
        with self.torch.inference_mode():
            for name, array_name, columns in parts:
                parameter = getattr(mlp, name).weight
                before = (parameter[:, units] if columns else parameter[units, :]).clone()
                after = converted[name]
                if columns:
                    parameter[:, units] = after
                else:
                    parameter[units, :] = after
                receipt['matrices'][name] = {
                    'changed_elements': int((after != before).sum().item()),
                    'selected_elements': int(after.numel()),
                    'actual_delta_norm': float(self.torch.linalg.vector_norm(after.float() - before.float()).item()),
                    'rounding_error_norm': float(np.linalg.norm(_array(after) - arrays[array_name])),
                }
        receipt['weight_sha256'] = self.weight_hashes(layer)
        return receipt

    def close(self):
        self.blocks = None
        self.model = None
        gc.collect()
        self.torch.cuda.empty_cache()


def load_runtime(model_path, layers=()):
    return Runtime(model_path, layers)
