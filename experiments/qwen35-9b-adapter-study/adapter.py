"""Portable version of the original bounded adapter and scoped forward hook."""
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import nn

RATIO = 0.08
LAYERS = ("15", "19", "20", "29")
SEED = 4182026


class FeatureAdapter(nn.Module):
    """One bottleneck coordinate for each of the selected teacher MLP channels."""

    def __init__(self, width, features, seed, device):
        super().__init__()
        self.encode = nn.Linear(width, features, bias=False, device=device)
        self.decode = nn.Linear(features, width, bias=False, device=device)
        with torch.no_grad():
            rng = torch.Generator(device=device).manual_seed(seed)
            self.encode.weight.copy_(torch.randn(self.encode.weight.shape, generator=rng,
                                                 device=device) * (.05 / width ** .5))
            self.decode.weight.zero_()

    def forward(self, hidden):
        code = self.encode(F.rms_norm(hidden.float(), (hidden.shape[-1],))).tanh()
        delta = self.decode(code)
        return code, delta


@contextmanager
def modify(model, adapters, mode="decode", starts=None, capture=None):
    def add(key,adapter):
        def hook(_module,args,native):
            hidden=args[0]
            if mode=="decode":
                hidden=hidden[:,-1:]
                base=native[:,-1:]
            else:
                base=native
            code,delta=adapter(hidden)
            limit=RATIO*base.detach().float().square().mean(-1,keepdim=True).sqrt()
            rms=delta.float().square().mean(-1,keepdim=True).clamp_min(1e-12).sqrt()
            delta=delta*(limit/rms.detach()).clamp(max=1)
            if starts is not None:
                tokenmask=torch.arange(hidden.shape[1],device=hidden.device)[None,:]>=starts[0][:,None]
                delta=delta*tokenmask[...,None]
            if capture is not None:
                capture[key]=code
            updated=base+delta.to(base.dtype)
            if mode=="decode" and native.shape[1]>1:
                return torch.cat((native[:,:-1],updated),dim=1)
            return updated
        return hook

    hooks=[model.model.layers[int(key)].mlp.register_forward_hook(add(key,adapter))
           for key,adapter in adapters.items()]
    try:
        yield
    finally:
        for h in hooks:
            h.remove()
