"""Install and detach the V21 residual at each request endpoint."""
from functools import partial

import torch
from safetensors.torch import load_file
from torch.nn import functional as F
from vllm.forward_context import get_forward_context


def text_backbone(model):
    target = getattr(model, "language_model", model).model
    if len(target.layers) != 32:
        raise RuntimeError("Expected the original 32-layer 9B student")
    return target


def last_rows(n_tokens):
    context = get_forward_context()
    metadata = context.attn_metadata
    if not isinstance(metadata, dict):
        raise RuntimeError("Expected eager, unmicrobatched attention metadata")
    for md in metadata.values():
        offsets = getattr(md, "query_start_loc", None)
        if offsets is not None and getattr(md, "num_actual_tokens", n_tokens) == n_tokens:
            return offsets[1:].long() - 1
    raise RuntimeError("Could not locate request endpoints for the V21 decode hook")


def residual(encode, decode, _module, args, native):
    rows = last_rows(native.shape[0])
    hidden = args[0].index_select(0, rows).float()
    output = native.index_select(0, rows)
    code = F.linear(F.rms_norm(hidden, (hidden.shape[-1],)), encode).tanh()
    update = F.linear(code, decode)
    bound = 0.08 * output.detach().float().square().mean(-1, keepdim=True).sqrt()
    norm = update.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
    return native.index_copy_(0, rows, output + (update * (bound / norm).clamp(max=1)).to(output.dtype))


class StudentWorker:
    @torch.no_grad()
    def math_student(self, parent_path=None):
        text = text_backbone(self.get_model())
        for hook in getattr(self, "_v21_hooks", ()):
            hook.remove()
        self._v21_hooks = []
        if parent_path is not None:
            device = str(next(text.parameters()).device)
            tensors = load_file(parent_path, device=device)
            layers = sorted({name.split(".")[0] for name in tensors}, key=int)
            for layer in layers:
                hook = partial(residual, tensors[f"{layer}.encode.weight"], tensors[f"{layer}.decode.weight"])
                self._v21_hooks.append(text.layers[int(layer)].mlp.register_forward_hook(hook))
        return {"parent": parent_path is not None}
