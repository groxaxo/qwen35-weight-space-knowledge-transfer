"""Original matched student fit with portable paths and explicit frozen inputs."""
import argparse
import functools
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn

from adapter import FeatureAdapter, SEED, modify
from run_adapter import chat, eos_id, load_student, pad

ROOT = Path(__file__).resolve().parent
V5_TRAINING = ROOT.parent / "v5/evidence/training.json"
DEVICE = "cuda:0"
STEPS = 132
SAMPLES = 24
CHAT = chat


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def event(stage, message, **fields):
    print(json.dumps({"stage": stage, "message": message, **fields}), flush=True)


def adapters_for(model, shapes):
    return nn.ModuleDict({
        key: FeatureAdapter(model.config.hidden_size, width, SEED + int(key), DEVICE)
        for key, width in shapes.items()
    })


def collate(records, tok):
    ids, mask, skip = pad([r[0] for r in records], tok)
    starts = torch.tensor([s + r[1] for s,r in zip(skip,records)], device=DEVICE)
    sample = torch.tensor([r[2] for r in records], device=DEVICE) + starts[:,None]
    y = torch.tensor([r[3] for r in records], device=DEVICE)
    return ids, mask, starts, sample, y


def gather(hidden, pos):
    return hidden[torch.arange(hidden.shape[0], device=hidden.device)[:, None], pos]


def target_text(row):
    return "```python\n" + row["reference"].strip() + "\n```"


def aligned_row(offsets, row, model, tokenizer):
    prefix = CHAT(tokenizer, row["prompt"])
    answer = tokenizer(target_text(row), add_special_tokens=False, return_offsets_mapping=True)
    boundaries = {0: 0}
    for index, (_, end) in enumerate(answer["offset_mapping"], 1):
        boundaries[end] = index
    offsets_for_row = offsets[row["id"]]
    if len(offsets_for_row) != SAMPLES:
        raise ValueError(f"Invalid offset count for {row['id']}")
    positions = [boundaries[offset] for offset in offsets_for_row]
    tokens = answer["input_ids"] + [eos_id(model, tokenizer)]
    return prefix + tokens, len(prefix) - 1, positions, [tokens[i] for i in positions]


def code_logits(model, ids, mask, positions):
    hidden=model.model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state
    return model.lm_head(gather(hidden,positions)).float()


def anchor_examples(model,tok):
    train=read(V5_TRAINING)
    anchors=[]
    for row in train["facts"][::34][:10]:
        prefix=chat(tok,row["prompt"])
        answer=tok.encode(row["answer"],add_special_tokens=False)+[eos_id(model,tok)]
        anchors.append((prefix+answer,list(range(len(prefix)-1,len(prefix)-1+len(answer)))))
    for row in train["raw_anchors"][::7][:8]:
        ids=tok.encode(row["text"],add_special_tokens=False)[:125]
        if len(ids)>=2:
            anchors.append((ids,np.linspace(0,len(ids)-2,12).astype(int).tolist()))
    cached=[]
    with torch.no_grad():
        for tokens,pos in anchors:
            ids,mask,_=pad([tokens],tok)
            positions=torch.tensor([pos],device=DEVICE)
            target=F.log_softmax(code_logits(model,ids,mask,positions),dim=-1)
            cached.append((ids,mask,positions,target))
    return cached


def fit(model,tok,rows,donor,anchors,name,*,adapter_width,output,microbatch_size):
    train=[training_row(row,model,tok) for row in rows]
    widths={layer:adapter_width if adapter_width is not None else target.shape[-1]
            for layer,target in donor.items()}
    if any(widths[layer] < target.shape[-1] for layer,target in donor.items()):
        raise ValueError("Adapter width must contain the original donor channels")
    if microbatch_size not in (1,2):
        raise ValueError("The logical two-example batch supports microbatches of one or two")
    adapter=adapters_for(model,widths)
    opt=torch.optim.AdamW(adapter.parameters(),lr=.00065,weight_decay=.01)
    rng=np.random.default_rng(SEED)
    # Preserve task family while crossing task identities in the shuffled control.
    shuffle=np.arange(len(rows))
    for kind in ("synthesis","repair"):
        idx=np.array([i for i,r in enumerate(rows) if r["kind"]==kind])
        shuffle[idx]=np.roll(idx,int(rng.integers(1,len(idx))))
    schedule=np.concatenate([rng.permutation(len(rows)) for _ in range(1+(2*STEPS)//len(rows))])
    capture={}
    starts=[None]
    stats=[]
    with modify(model,adapter,"all",starts,capture):
        for step in range(1,STEPS+1):
            idx=schedule[(step-1)*2:step*2]
            opt.zero_grad(set_to_none=True)
            ce_total=0.0
            aux_total=0.0
            for offset in range(0,len(idx),microbatch_size):
                subset=idx[offset:offset+microbatch_size]
                ids,mask,starts[0],pos,labels=collate([train[i] for i in subset],tok)
                logits=code_logits(model,ids,mask,pos)
                ce=F.cross_entropy(logits.flatten(0,1),labels.flatten())
                aux=ce.new_zeros(())
                if name!="answer_only":
                    relevant=subset if name=="mri" else shuffle[subset]
                    aux=torch.stack([F.mse_loss(
                        gather(values[...,:donor[layer].shape[-1]],pos),
                        donor[layer][relevant].float())
                        for layer,values in capture.items()]).mean()
                weight=len(subset)/len(idx)
                ((ce+.65*aux)*weight).backward()
                ce_total=ce_total+ce.detach()*weight
                aux_total=aux_total+aux.detach()*weight
                capture.clear()
                del logits,ce,aux
            ids,mask,positions,target=anchors[(step-1)%len(anchors)]
            starts[0]=torch.zeros(1,device=DEVICE,dtype=torch.long)
            anchor=F.kl_div(F.log_softmax(code_logits(model,ids,mask,positions),dim=-1),
                            target,reduction="batchmean",log_target=True)/positions.shape[-1]
            (3*anchor.clamp_min(0)).backward()
            capture.clear()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(),1.0)
            opt.step()
            if step==1 or step%12==0 or step==STEPS:
                stat={"done":step,"total":STEPS, "loss":float(ce_total+.65*aux_total+3*anchor.detach()),
                      "code_ce":float(ce_total),"activation_mse":float(aux_total),"anchor_kl":float(anchor.detach())}
                stats.append(stat)
                event("fit",f"{name} · update {step}/{STEPS}",arm=name,**stat)
    path=output
    staging=path.with_suffix(".tmp")
    save_file({i:value.detach().cpu().contiguous() for i,value in adapter.state_dict().items()},staging)
    staging.replace(path)
    return {"file":path.name,"sha256":sha(path),"history":stats}


def main():
    global training_row, V5_TRAINING
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["answer_only", "mri", "shuffled"])
    cli.add_argument("output", type=Path)
    cli.add_argument("--width", type=int, choices=[64, 128, 256], default=64)
    cli.add_argument("--microbatch", type=int, choices=[1, 2], default=1)
    cli.add_argument("--model", help="Local directory for the pinned base snapshot")
    cli.add_argument("--donor", type=Path, help="Override the published donor file")
    cli.add_argument("--offsets", type=Path, default=ROOT / "evidence/fit_offsets.json")
    cli.add_argument("--v5-training", type=Path, default=V5_TRAINING)
    args = cli.parse_args()

    V5_TRAINING = args.v5_training
    donor_provenance = read(ROOT / "evidence/teacher_summary.json")
    fit_path = ROOT / "data/fit.json"
    manifest = read(ROOT / "data/manifest.json")
    if sha(fit_path) != manifest["splits"]["fit"]["sha256"]:
        raise ValueError("Frozen fit corpus hash mismatch")
    if sha(args.offsets) != donor_provenance["offsets_sha256"]:
        raise ValueError("Frozen alignment hash mismatch")
    if sha(V5_TRAINING) != "13c9ae8d5458adb1000cc66adbc069c4d3cb202967330741ce244ff7fc4bdf72":
        raise ValueError("Frozen V5 anchor input hash mismatch")
    if args.output.exists():
        cli.error("choose a new output path")
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    model, tokenizer = load_student(args.model)
    rows = read(fit_path)
    if args.donor is None:
        from huggingface_hub import hf_hub_download
        from run_adapter import REPO_ID
        args.donor = Path(hf_hub_download(REPO_ID, "reproduction/donor.safetensors"))
    if sha(args.donor) != donor_provenance["donor_sha256"]:
        raise ValueError("Frozen teacher tensor hash mismatch")
    donor = load_file(args.donor, device=DEVICE)
    training_row = functools.partial(aligned_row, read(args.offsets))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = fit(model, tokenizer, rows, donor, anchor_examples(model, tokenizer), args.mode,
                 adapter_width=args.width, output=args.output, microbatch_size=args.microbatch)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
