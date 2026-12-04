"""Named worker commands for the offline Qwen4 experiment."""

from dataclasses import replace
from functools import partial

import torch


def configure_hooks(model, action, layers=(), channels=(), positions=(), means=None):
    text = model.language_model.model
    if action == "read":
        captured = {}
        for layer, values in text._coding_mri_values.items():
            array = values.float().cpu().numpy()
            captured[layer] = (array.shape, array.tobytes())
    for hook in getattr(text, "_coding_mri_hooks", ()):
        hook.remove()
    text._coding_mri_hooks = []
    text._coding_mri_values = {}
    if action == "read":
        return captured
    resident = range(text.start_layer, text.end_layer)
    if action == "clear":
        return list(resident)

    def operation(layer, _module, _inputs, output):
        fused = not isinstance(output, torch.Tensor)
        routed = output.routed if fused else output
        if routed.ndim != 2 or routed.shape[-1] != text.config.hidden_size:
            raise RuntimeError(f"Unexpected Qwen4 feed-forward shape {tuple(routed.shape)}")
        if action == "capture":
            if layer in text._coding_mri_values:
                raise RuntimeError("Capture expected a single forward pass")
            rows = list(positions) if positions else slice(None)
            indices = list(channels[layer]) if isinstance(channels, dict) else slice(None)
            values = routed[rows][:, indices].float()
            if fused:
                gated = output.shared_gate[rows].float().sigmoid() * output.shared[rows][:, indices].float()
                values = values + gated
            text._coding_mri_values[layer] = values.detach().clone()
            return None

        indices = list(channels[layer]) if isinstance(channels, dict) else list(channels)
        base = routed.clone()
        center = 0 if means is None else torch.as_tensor(means[layer], device=routed.device, dtype=routed.dtype)
        base[:, indices] = center
        if fused:
            shared = output.shared.clone()
            shared[:, indices] = 0
            return replace(output, routed=base, shared=shared)
        return base

    for layer in layers:
        if layer in resident:
            hook = text.layers[layer].mlp.register_forward_hook(partial(operation, layer))
            text._coding_mri_hooks.append(hook)
    return [layer for layer in layers if layer in resident]


class CodingWorker:
    def coding_hooks(self, action, layers=(), channels=(), positions=(), means=None):
        return configure_hooks(self.get_model(), action, layers, channels, positions, means)
