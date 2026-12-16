"""Paged 9B inference hooks for V21/V23 residuals and V24 weight edits."""
from functools import partial

import numpy as np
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


def residual(encode, decode, channels, _module, args, native):
    rows = last_rows(native.shape[0])
    hidden = args[0].index_select(0, rows).float()
    output = native.index_select(0, rows)
    code = F.linear(F.rms_norm(hidden, (hidden.shape[-1],)), encode).tanh()
    update = F.linear(code, decode)
    if channels is not None:
        update = torch.zeros_like(output, dtype=update.dtype).index_copy_(1, channels, update)
    bound = 0.08 * output.detach().float().square().mean(-1, keepdim=True).sqrt()
    norm = update.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
    return native.index_copy_(0, rows, output + (update * (bound / norm).clamp(max=1)).to(output.dtype))


class StudentWorker:
    @torch.no_grad()
    def math_student(self, parent_path=None, adapter_path=None, channels=None, patch_path=None):
        model = self.get_model()
        text = text_backbone(model)
        for hook in getattr(self, "_math_transfer_hooks", ()):
            hook.remove()
        for weight, dimension, indices, original in getattr(self, "_math_transfer_restore", ()):
            restored=original.to(device=weight.device)
            if dimension is None:
                weight.copy_(restored)
            else:
                weight.index_copy_(dimension,indices,restored)
        self._math_transfer_hooks = []
        self._math_transfer_restore = []
        device = next(text.parameters()).device
        for path, mapping in ((parent_path, None), (adapter_path, channels)):
            if path is None:
                continue
            tensors = load_file(path, device=str(device))
            for key in sorted({name.split(".")[0] for name in tensors}, key=int):
                mlp = text.layers[int(key)].mlp
                selected = None if mapping is None else torch.tensor(mapping[key], device=device, dtype=torch.long)
                self._math_transfer_hooks.append(mlp.register_forward_hook(partial(
                    residual, tensors[f"{key}.encode.weight"], tensors[f"{key}.decode.weight"], selected)))
        if patch_path is not None:
            with np.load(patch_path, allow_pickle=False) as patch:
                for key in sorted({name.split(".")[0] for name in patch.files if name.startswith("l")}):
                    self.edit_math_layer(text.layers[int(key[1:])].mlp, patch, key, device)
        return {"parent": parent_path is not None, "targeted": adapter_path is not None,
                "weight_patch": patch_path is not None}

    def edit_math_layer(self, mlp, archive, key, device):
        fused = mlp.gate_up_proj.weight
        down = mlp.down_proj.weight
        count = fused.shape[0] // 2
        a = lambda name: torch.as_tensor(archive[f"{key}.{name}"], device=device)
        if f"{key}.units" in archive:
            units = a("units").long()
            gate_up = torch.cat((units, units + count))
            self._math_transfer_restore.extend(((fused,0,gate_up,fused.index_select(0,gate_up).cpu()),
                                                (down,1,units,down.index_select(1,units).cpu())))
            fused.index_copy_(0, gate_up, torch.cat((a("gate"), a("up"))).to(fused.dtype))
            down.index_copy_(1, units, a("down").to(down.dtype))
        else:
            for name, tensor in (("gate", fused[:count]), ("up", fused[count:]), ("down", down)):
                if f"{key}.{name}_a" in archive:
                    self._math_transfer_restore.append((tensor,None,None,tensor.cpu()))
                    aa, bb = a(f"{name}_a"), a(f"{name}_b")
                    for start in range(0, len(tensor), 512):
                        sl = slice(start, start+512)
                        tensor[sl].copy_((tensor[sl].float() + bb[sl].float() @ aa.float()).to(tensor.dtype))
