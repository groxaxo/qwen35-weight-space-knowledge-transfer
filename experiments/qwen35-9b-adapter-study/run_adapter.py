"""Load the frozen text model and optionally attach the released coding adapter."""
import argparse
from contextlib import nullcontext
import hashlib
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn

from adapter import FeatureAdapter, LAYERS, SEED, modify

BASE_MODEL = "Qwen/Qwen3.5-9B"
BASE_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
REPO_ID = "groxaxo/Qwen3.5-9B-Answer-Only-Coding-Adapter"
WEIGHTS = "w64_answer_only.safetensors"
WEIGHTS_SHA256 = "8332ea15e7ef1cdf2c8bda3d04722a1052a01d0888a87a8b2ab2758f7ca6496d"


def chat(tok, prompt):
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    return tok.encode(text, add_special_tokens=False)


def eos_id(model, tok):
    configured = model.generation_config.eos_token_id
    if isinstance(configured, list):
        return tok.eos_token_id if tok.eos_token_id in configured else configured[0]
    return configured if configured is not None else tok.eos_token_id


def pad(sequences, tok, device="cuda:0"):
    width = max(map(len, sequences))
    missing = [width - len(sequence) for sequence in sequences]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ids = torch.tensor([[pad_id] * left + sequence for left, sequence in zip(missing, sequences)],
                       device=device)
    mask = torch.arange(width, device=device)[None, :] >= torch.tensor(missing, device=device)[:, None]
    return ids, mask.long(), missing


def load_student(local_model=None, device="cuda:0"):
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM

    model_id = local_model or BASE_MODEL
    options = {"local_files_only": True} if local_model else {"revision": BASE_REVISION}
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False, **options)
    model = Qwen3_5ForCausalLM.from_pretrained(
        model_id, trust_remote_code=False, dtype=torch.bfloat16,
        device_map={"": device}, attn_implementation="eager", **options,
    ).eval().requires_grad_(False)
    if model.config.hidden_size != 4096 or len(model.model.layers) != 32:
        raise ValueError("Expected the 32-layer Qwen3.5-9B text model")
    return model, tokenizer


def published_weights():
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(REPO_ID, WEIGHTS))


def load_adapter(path, device, expected_sha=None):
    path = Path(path)
    if expected_sha:
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected_sha:
            raise ValueError(f"Adapter SHA-256 mismatch for {path}")
    tensors = load_file(path)
    width = tensors[f"{LAYERS[0]}.encode.weight"].shape[0]
    if width not in (64, 128, 256):
        raise ValueError(f"Unexpected adapter width {width}")
    shapes = {f"{layer}.{projection}.weight": shape for layer in LAYERS
              for projection, shape in (("encode", (width, 4096)), ("decode", (4096, width)))}
    if {key: tuple(value.shape) for key, value in tensors.items()} != shapes:
        raise ValueError("Checkpoint tensor names or shapes are invalid")
    if any(value.dtype != torch.float32 or not torch.isfinite(value).all() for value in tensors.values()):
        raise ValueError("Expected finite FP32 adapter tensors")
    adapter = nn.ModuleDict({layer: FeatureAdapter(4096, width, SEED + int(layer), device)
                             for layer in LAYERS})
    adapter.load_state_dict(tensors, strict=True)
    return adapter.eval().requires_grad_(False)


@torch.no_grad()
def generate_batch(model, tokenizer, encoded, max_new_tokens=320):
    device = next(model.parameters()).device
    ids, mask, _ = pad(encoded, tokenizer, device)
    generated = model.generate(
        input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens, do_sample=False,
        use_cache=True, num_beams=1, logits_to_keep=1,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    )
    return tokenizer.batch_decode(generated[:, ids.shape[1]:], skip_special_tokens=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prompt")
    cli.add_argument("--model", help="Local directory for the pinned base snapshot")
    cli.add_argument("--coding", action="store_true", help="Enable the published coding adapter for this request")
    cli.add_argument("--weights", type=Path, help="Use a local checkpoint with --coding")
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--max-new-tokens", type=int, default=320)
    args = cli.parse_args()
    if args.weights and not args.coding:
        cli.error("--weights requires --coding")
    model, tokenizer = load_student(args.model, args.device)
    scope = nullcontext()
    if args.coding:
        adapter = load_adapter(args.weights or published_weights(), args.device,
                               None if args.weights else WEIGHTS_SHA256)
        scope = modify(model, adapter)
    with scope:
        print(generate_batch(model, tokenizer, [chat(tokenizer, args.prompt)], args.max_new_tokens)[0])


if __name__ == "__main__":
    main()
