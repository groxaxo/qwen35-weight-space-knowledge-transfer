"""Replay the archived ordinary-route and always-on preservation probes."""
import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import re
import sys
import time
import unicodedata

import torch
import torch.nn.functional as F

from adapter import modify
from evaluate import published_arm
from run_adapter import chat, load_adapter, load_student

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT.parents[1]))
from scoring import score_answer


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def say(**fields):
    print(json.dumps(fields), flush=True)


def norm(s):
    s=unicodedata.normalize('NFKC',str(s)).casefold().strip()
    s=re.sub(r'^(?:answer|result|output|respuesta)\s*:\s*','',s)
    return re.sub(r'\s+',' ',s).strip(' .\n\t"\'_*'+chr(96))


def evaluate(model,tok,cases,name):
    start=time.monotonic();rows=[]
    for i,c in enumerate(cases):
        ids=torch.tensor([chat(tok,c['prompt'])],device='cuda',dtype=torch.long)
        with torch.inference_mode():
            pred=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),
                do_sample=False,num_beams=1,max_new_tokens=32,use_cache=True,
                logits_to_keep=1,pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
        raw=tok.decode(pred[0,ids.shape[1]:],skip_special_tokens=True).strip()
        correct=norm(raw) in {norm(a) for a in c['answers']}
        rows.append({'id':c['id'],'group':c['group'],'fact_id':c.get('fact_id'),'output':raw,'correct':bool(correct),
            'secondary_alias_match':bool(score_answer(raw,c['answers'])['correct']) if c.get('fact_id') else bool(correct)})
        if (i+1)%30==0:say(stage='generation',arm=name,done=i+1,total=len(cases))
    counts={}
    for label,subset in [('edited',[x for x in rows if x['fact_id']]),('preservation',[x for x in rows if not x['fact_id']])]+[(g,[x for x in rows if x['group']==g]) for g in sorted(set(x['group'] for x in rows))]:
        counts[label]={'correct':sum(x['correct'] for x in subset),'total':len(subset),'secondary_alias_match':sum(x['secondary_alias_match'] for x in subset)}
    say(stage='generation_done',arm=name,counts=counts,seconds=round(time.monotonic()-start,1))
    return {'predictions':rows,'counts':counts,'seconds':round(time.monotonic()-start,2)}


def perplexity(model,tok,path):
    losses=[]
    with torch.inference_mode():
        for row in jsonl(path):
            ids=torch.tensor([tok.encode(row['text'],add_special_tokens=False)[:256]],device='cuda',dtype=torch.long)
            # Explicit shifted CE over all tokens; same token budget as original probe.
            logits=model(input_ids=ids,use_cache=False).logits[0,:-1].float()
            loss=F.cross_entropy(logits,ids[0,1:],reduction='sum').item()
            losses.append((loss,ids.shape[1]-1))
    total=sum(n for loss,n in losses);return {'ppl':math.exp(sum(l for l,n in losses)/total),'tokens':total,'paragraphs':len(losses)}

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", help="Local directory for the pinned base snapshot")
    cli.add_argument("--stress", action="store_true", help="Also run the selected adapter on every legacy prompt")
    args = cli.parse_args()
    if not torch.cuda.is_available():
        cli.error("CUDA is required for this replay")
    model, tokenizer = load_student(args.model)
    cases = json.loads((ROOT.parent / "v5/evidence/sealed_test.json").read_text())["cases"]
    corpus = ROOT.parents[1] / "data/sealed/generic_test.jsonl"
    expected = json.loads((ROOT / "evidence/ordinary.json").read_text())["pilot"]
    adapter = None
    if args.stress:
        path, sha256 = published_arm("w64_answer_only", "evaluation")
        adapter = load_adapter(path, "cuda:0", sha256)
    for stage in (("before", "stress", "after") if adapter is not None else ("before",)):
        with modify(model, adapter) if stage == "stress" else nullcontext():
            observed = evaluate(model, tokenizer, cases, stage)
            ppl = perplexity(model, tokenizer, corpus)["ppl"]
        print(json.dumps({"stage": stage, "cases": len(cases), "ppl": ppl,
                          "exact": expected["predictions"] == observed["predictions"]}, indent=2))
        if stage != "stress" and (observed["predictions"] != expected["predictions"] or ppl != expected["ppl"]):
            raise RuntimeError("Detached replay differs from the archived ordinary route")


if __name__ == "__main__":
    main()
