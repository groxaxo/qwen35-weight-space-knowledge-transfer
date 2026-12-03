"""Small raw-text language-model loss probe; not a full capability benchmark."""
from __future__ import annotations
import math
import time
import numpy as np
from common import jsonl, digest

def measure(runtime,path,max_tokens=256):
    rows=jsonl(path); losses=[];started=time.monotonic()
    for i,row in enumerate(rows):
        text=row['text']
        encoded=runtime.tokenizer(text,return_tensors='pt',truncation=True,
                                  max_length=max_tokens,add_special_tokens=False)
        ids=encoded['input_ids'].to(runtime.device)
        if ids.shape[1]<2:raise ValueError('Language probe text is too short')
        with runtime.torch.inference_mode():
            result=runtime.model(input_ids=ids,labels=ids,use_cache=False,logits_to_keep=0)
            loss=float(result.loss.detach().float().cpu())
        if not math.isfinite(loss):raise RuntimeError('Nonfinite generic language loss')
        losses.append({'id':row.get('id',str(i)),'tokens':int(ids.shape[1]-1),'nll':loss})
        del result
    total=sum(x['tokens'] for x in losses)
    mean=sum(x['tokens']*x['nll'] for x in losses)/total
    return {'dataset_sha256':digest(path),'paragraphs':len(rows),'tokens':total,
            'max_tokens_per_paragraph':max_tokens,'mean_nll':mean,'perplexity':math.exp(mean),
            'rows':losses,'seconds':time.monotonic()-started,
            'scope':'Small raw-text preservation probe; not a general capability benchmark.'}
