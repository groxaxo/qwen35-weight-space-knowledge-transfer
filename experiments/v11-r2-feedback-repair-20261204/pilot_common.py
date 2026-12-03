from pathlib import Path
import ast,collections,concurrent.futures,gc,hashlib,json,math,os,random,re,sys,time
import numpy as np
import torch
import torch.nn.functional as F
R=Path(__file__).resolve().parent
V=Path(os.environ.get('CCNT_V5_REFERENCE', str(R.parent/'v6-causal-coding-neuron-transfer-20261203'/'v5_reference'))).resolve()
sys.path.insert(0,str(V))
import run_v5 as old
from common import atomic_json,atomic_npz,digest,read_json,load_npz,jsonl
from sandbox import Sandbox
RUN=R/'runs'
P=read_json(R/'protocol.json')
BOX=Sandbox({'sandbox':{'image':P['docker_image'],'timeout_seconds':20}})
def say(**d):print(json.dumps(d,ensure_ascii=False),flush=True)
def put(name,obj):atomic_json(RUN/name,obj)
def split(name):
 path=R/(name+'.json');assert digest(path)==P['data_sha256'][name]
 return read_json(path)
def seed():
 torch.manual_seed(P['seed']);np.random.seed(P['seed']);random.seed(P['seed']);torch.set_num_threads(4)
 assert torch.cuda.device_count()==1 and '3090' in torch.cuda.get_device_name(0)
def load(role):
 m,t=old.load_model(role);t.padding_side='left'
 if t.pad_token_id is None:t.pad_token_id=t.eos_token_id
 return m,t
def integrity():
 ref=read_json(V/'runs/import_receipt.json')['models']
 result={}
 for role in ('student','teacher'):
  p=V/'models'/('student08b' if role=='student' else 'teacher4b')
  result[role]={k:digest(p/k) for k in ref[role]}
  assert result[role]==ref[role]
 assert digest(V/'runs/v5_step350.npz')==P['baseline_v5_sha256']
 return result
def code_text(code):return chr(96)*3+'python\n'+code.strip()+'\n'+chr(96)*3
def copy_prompt(target):return 'Copy the following Python implementation exactly, including code fencing, without changing or explaining it:\n\n'+target
def seq(m,t,prompt,target):
 q=old.chat(t,prompt);a=t.encode(target,add_special_tokens=False)+[old.eos_id(m,t)]
 if len(a)>P['max_answer_tokens']+1:return None
 return q+a,len(q)
def positions(ids,start,n=16):
 return np.unique(np.linspace(start-1,len(ids)-2,min(n,len(ids)-start),dtype=np.int64))
ALLOW={'json','math','collections','itertools','functools','typing','heapq','bisect','re','statistics','decimal','fractions','string','datetime','random','cmath','copy','operator','dataclasses','enum','queue','array','calendar'}
FORBID={'open','exec','eval','compile','__import__','getattr','setattr','delattr','globals','locals','vars','breakpoint','input','print','exit','quit'}
def checked(raw,signature):
 blocks=re.findall(r'\x60{3}(?:python|py)?\s*\n(.*?)\x60{3}',raw,re.S|re.I)
 code=(blocks[0] if blocks else raw).strip()+'\n'
 if len(code)>12000:raise ValueError('excess source length')
 tree=ast.parse(code)
 name=re.search(r'\bdef\s+([A-Za-z_]\w*)',signature).group(1)
 if not any(isinstance(n,ast.FunctionDef) and n.name==name for n in tree.body):raise ValueError('missing required function')
 for n in tree.body:
  if not isinstance(n,(ast.Import,ast.ImportFrom,ast.FunctionDef,ast.ClassDef,ast.Assign,ast.AnnAssign)) and not (isinstance(n,ast.Expr) and isinstance(n.value,ast.Constant)):raise ValueError('unexpected top-level statement')
 for n in ast.walk(tree):
  if isinstance(n,ast.Import) and any(a.name.split('.')[0] not in ALLOW for a in n.names):raise ValueError('import not allowed')
  if isinstance(n,ast.ImportFrom) and ((n.module or '').split('.')[0] not in ALLOW or n.level):raise ValueError('import not allowed')
  if isinstance(n,ast.Name) and n.id in FORBID:raise ValueError('restricted name')
  if isinstance(n,ast.Attribute) and n.attr.startswith('__'):raise ValueError('restricted attribute')
 return code
def grade(r,raw):
 try:
  c=checked(raw,r['signature']);res=BOX.validate({'solution.py':c},r['tests'])
  return {'id':r['id'],'passed':bool(res.get('passed')),'raw':raw,'code':c,'receipt':res}
 except Exception as e:return {'id':r['id'],'passed':False,'raw':raw,'error':str(e)[:500]}
def generate(m,t,prompts,budget=None,bs=None):
 budget=budget or P['generation_budget'];bs=bs or P['batch_size']
 # Fixed original ordering, prompt batch sizes and greedy settings across arms.
 result=[]
 for i in range(0,len(prompts),bs):
  encoded=[old.chat(t,x) for x in prompts[i:i+bs]]
  w=max(map(len,encoded));pad=t.pad_token_id
  x=torch.tensor([[pad]*(w-len(v))+v for v in encoded],device='cuda')
  mask=torch.tensor([[0]*(w-len(v))+[1]*len(v) for v in encoded],device='cuda')
  with torch.inference_mode():
   y=m.generate(input_ids=x,attention_mask=mask,do_sample=False,num_beams=1,max_new_tokens=budget,use_cache=True,logits_to_keep=1,pad_token_id=pad)
  result.extend(t.batch_decode(y[:,w:],skip_special_tokens=True))
  if len(prompts)>1 and ((i//bs)%4==0 or len(result)==len(prompts)):say(stage='generate',done=len(result),total=len(prompts))
 return [x.strip() for x in result]
def evaluate(m,t,rows,name):
 start=time.monotonic()
 result=[]
 for i in range(0,len(rows),32):
  batch=rows[i:i+32]
  out=generate(m,t,[x['prompt'] for x in batch])
  with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:result.extend(ex.map(grade,batch,out))
  put(name+'.json',{'complete':len(result)==len(rows),'passed':sum(x['passed'] for x in result),'total':len(rows),'predictions':result})
  say(stage='code_evaluation',arm=name,done=len(result),total=len(rows),passed=sum(x['passed'] for x in result))
 res={'complete':True,'passed':sum(x['passed'] for x in result),'total':len(rows),'predictions':result,'seconds':round(time.monotonic()-start,2)}
 put(name+'.json',res)
 return res
def passing(rows,res,m,t):
 byid={x['id']:x for x in res['predictions'] if x['passed']}
 out=[]
 for r in rows:
  if r['id'] not in byid:continue
  target=code_text(byid[r['id']]['code'])
  if seq(m,t,r['prompt'],target):
   out.append({'id':r['id'],'prompt':r['prompt'],'target':target})
 return out
def apply_v5(m):
 base=old.snapshot(m)
 assert digest(V/'runs/v5_step350.npz')==P['baseline_v5_sha256']
 old.apply(m,base,load_npz(V/'runs/v5_step350.npz'))
def preserve(m,t,stage,name):
 cases=read_json(V/('validation.json' if stage=='validation' else 'sealed_test.json'))['cases']
 # Same singleton decoder protocol as measured V5; no changes to prior suite.
 rows=[]
 for c in cases:
  x=generate(m,t,[c['prompt']],budget=32,bs=1)[0]
  rows.append({'id':c['id'],'fact_id':c.get('fact_id'),'output':x,'correct':old.norm(x) in {old.norm(z) for z in c['answers']}})
 corpus=V/'source_v3/data'/('generic_validation.jsonl' if stage=='validation' else 'sealed/generic_test.jsonl')
 pp=old.perplexity(m,t,corpus)
 res={'correct':sum(x['correct'] for x in rows),'total':len(rows),'facts':sum(x['correct'] for x in rows if x['fact_id']),'controls':sum(x['correct'] for x in rows if not x['fact_id']),'predictions':rows,'ppl':pp['ppl'],'ppl_tokens':pp['tokens']}
 put(name+'.json',res);say(stage='preservation',arm=name,**{k:v for k,v in res.items() if k!='predictions'})
 return res
def nll(m,t,examples,copy=False,n=24):
 ce=0.;count=0
 with torch.inference_mode():
  for e in examples:
   z=seq(m,t,copy_prompt(e['target']) if copy else e['prompt'],e['target'])
   if z is None:continue
   ids,start=z;pos=positions(ids,start,n);ix=torch.tensor(pos,device='cuda')
   x=torch.tensor([ids],device='cuda')
   logits=m(input_ids=x,use_cache=False,logits_to_keep=ix).logits[0].float()
   ce+=F.cross_entropy(logits,x[0,ix+1],reduction='sum').item();count+=len(pos)
 return {'ce':ce/max(count,1),'tokens':count}
def clear(m=None):
 gc.collect();torch.cuda.empty_cache()
