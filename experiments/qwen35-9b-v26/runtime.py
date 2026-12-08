"""Load the pinned BF16 model and provide the archived generation settings."""
from collections.abc import Mapping
import os
from pathlib import Path

from common import MODEL_ID, MODEL_REV, PARENT_FILE, PARENT_REPO, PARENT_REV, PARENT_SHA, sha


BASE_FILES = {
    'config.json': 'd0883072e01861ed0b2d47be3c16c36a8e81c224c7ffaa310c6558fb3f932b05',
    'model.safetensors.index.json': '26d3539b516be613f39563617cb9d33b3f83d401298125be392c80cefb8f7fe5',
}


def engine_for_student():
    from vllm import LLM

    local = os.getenv('V26_MODEL_DIR')
    if local:
        directory = Path(local).resolve()
        for filename, digest in BASE_FILES.items():
            if sha(directory/filename) != digest:
                raise ValueError(f'Base revision fingerprint differs for {filename}')
    return LLM(model=str(directory) if local else MODEL_ID,
               revision=None if local else MODEL_REV,
               dtype='bfloat16', language_model_only=True, enforce_eager=True,
               max_model_len=4096, max_num_batched_tokens=8192, max_num_seqs=48,
               gpu_memory_utilization=.92, enable_prefix_caching=False,
               enable_chunked_prefill=True, enable_flashinfer_autotune=False,
               worker_extension_cls='math_student_worker.StudentWorker')


def options(arm):
    if arm == 'frozen':
        return (None,), {'parent': None}
    if arm != 'v21':
        raise ValueError(f'Unrecognized evaluation arm: {arm}')
    local = os.getenv('V26_V21_WEIGHTS')
    if local:
        path = Path(local).resolve()
    else:
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(PARENT_REPO, PARENT_FILE, revision=PARENT_REV, token=False))
    if sha(path) != PARENT_SHA:
        raise ValueError('V21 adapter SHA-256 mismatch')
    return (str(path),), {'parent': PARENT_SHA}


def prompt_ids(engine, prompt):
    encoded=engine.get_tokenizer().apply_chat_template([{"role":"user","content":prompt}],
                                                         tokenize=True, add_generation_prompt=True,
                                                         enable_thinking=False)
    return encoded["input_ids"] if isinstance(encoded, Mapping) else encoded


def generate(engine, prompts, limit, *, logprobs=None):
    from vllm import SamplingParams

    sampling=SamplingParams(temperature=0, max_tokens=limit, logprobs=logprobs)
    outputs=[]
    pack=[]
    length=0
    for p in prompts:
        if pack and length+len(p)>8192:
            outputs.extend(engine.generate(pack,sampling,use_tqdm=False))
            pack=[]
            length=0
        pack.append({"prompt_token_ids":p})
        length+=len(p)
    if pack:
        outputs.extend(engine.generate(pack,sampling,use_tqdm=False))
    return outputs


def paired(candidate, base):
    import numpy as np

    groups={}
    for a,b in zip(candidate,base,strict=True):
        if a["id"]!=b["id"]:
            raise ValueError("Evaluation pairs use different tasks")
        groups.setdefault(a["family"],[]).append(int(a["correct"])-int(b["correct"]))
    shape=12000
    draws=np.zeros(shape)
    rng=np.random.default_rng(23242026)
    wins=losses=0
    for group in groups.values():
        counts=np.bincount(np.asarray(group)+1,minlength=3)
        sample=rng.multinomial(len(group),counts/len(group),size=shape)
        draws+=sample[:,2]-sample[:,0]
        wins+=int(counts[2]);losses+=int(counts[0])
    return {"wins":wins,"losses":losses,"difference_pp":100*(wins-losses)/len(base),
            "ci95_pp":(np.quantile(draws,[.025,.975])*100/len(base)).tolist()}
