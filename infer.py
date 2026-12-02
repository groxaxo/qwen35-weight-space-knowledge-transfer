#!/usr/bin/env python3
"""Ordinary inference from the complete checkpoint; no experiment data needed."""
import argparse
import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--model',required=True)
p.add_argument('--prompt',required=True)
p.add_argument('--max-new-tokens',type=int,default=128)
a=p.parse_args()
torch.set_num_threads(4)
tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True,trust_remote_code=False)
model=Qwen3_5ForCausalLM.from_pretrained(a.model,local_files_only=True,trust_remote_code=False,
    dtype=torch.bfloat16,device_map={'':'cuda:0'},attn_implementation='eager').eval()
text=tok.apply_chat_template([{'role':'user','content':a.prompt}],tokenize=False,
                            add_generation_prompt=True,enable_thinking=False)
inputs=tok(text,return_tensors='pt',add_special_tokens=False).to(model.device)
with torch.inference_mode():
    output=model.generate(**inputs,max_new_tokens=a.max_new_tokens,do_sample=False,
                          logits_to_keep=1,pad_token_id=tok.pad_token_id or tok.eos_token_id)
print(tok.decode(output[0,inputs.input_ids.shape[1]:],skip_special_tokens=True).strip())
