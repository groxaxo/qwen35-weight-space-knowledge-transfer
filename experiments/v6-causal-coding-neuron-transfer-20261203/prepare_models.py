"""Fetch only the pinned upstream model artifacts, or validate preexisting model directories."""
from pathlib import Path
import os,json,hashlib
R=Path(__file__).resolve().parent
V=Path(os.environ.get('CCNT_V5_REFERENCE',str(R/'v5_reference'))).resolve()
MODELS={'student':('student08b','Qwen/Qwen3.5-0.8B','2fc06364715b967f1860aea9cf38778875588b17'),
        'teacher':('teacher4b','Qwen/Qwen3.5-4B','851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a')}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4<<20),b''):h.update(b)
 return h.hexdigest()
def main():
 from huggingface_hub import snapshot_download
 ref=json.loads((V/'runs/import_receipt.json').read_text())['models']
 for role,(name,repo,revision) in MODELS.items():
  d=V/'models'/name
  if not d.exists():
   snapshot_download(repo_id=repo,revision=revision,local_dir=d,
    allow_patterns=['config.json','generation_config.json','chat_template.jinja','tokenizer*','merges.txt','vocab.json','model*.safetensors','model.safetensors.index.json','preprocessor_config.json'])
  for file,digest in ref[role].items():
   assert sha(d/file)==digest,(role,file,'checkpoint hash mismatch')
  print(role,'all expected shards verified')
if __name__=='__main__':main()
