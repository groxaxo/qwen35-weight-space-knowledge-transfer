from pilot_common import *
from contextlib import contextmanager
def profile(m,t,examples):
 layers=[a for a,b in P['layers']]
 stats={l:{d:{'sum':torch.zeros(9216,device='cuda'),'abs':torch.zeros(9216,device='cuda'),'n':0} for d in ('code','copy')} for l in layers}
 ctx={'domain':None,'pos':None};hooks=[]
 def make(l):
  def hook(_m,args):
   z=args[0][0,ctx['pos']].float()
   s=stats[l][ctx['domain']];s['sum']+=z.sum(0);s['abs']+=z.abs().sum(0);s['n']+=len(z)
  return hook
 for l in layers:hooks.append(m.model.layers[l].mlp.down_proj.register_forward_pre_hook(make(l)))
 try:
  with torch.inference_mode():
   for i,e in enumerate(examples):
    for domain in ('code','copy'):
     ids,start=seq(m,t,e['prompt'] if domain=='code' else copy_prompt(e['target']),e['target'])
     ctx.update(domain=domain,pos=positions(ids,start,16))
     m.model(input_ids=torch.tensor([ids],device='cuda'),use_cache=False)
    if (i+1)%32==0:say(stage='teacher_profile',done=i+1,total=len(examples))
 finally:
  for h in hooks:h.remove()
 arrays={};records=[]
 for l in layers:
  a,b=stats[l]['code'],stats[l]['copy']
  ea=a['abs']/a['n'];eb=b['abs']/b['n']
  mean=b['sum']/b['n']
  norm=m.model.layers[l].mlp.down_proj.weight.detach().float().norm(dim=0)
  energy=(ea+eb)*norm/2
  # Need both selectivity and absolute contribution; suppress low-energy units.
  score=(ea-eb)/(ea+eb+1e-6)*torch.sqrt(energy.clamp_min(0))
  ids=score.argsort(descending=True,stable=True)[:P['causal_group_size']]
  rng=np.random.default_rng(P['seed']+l);excluded=set(ids.tolist());controls=[]
  # Greedy activation-energy matching among units with less selectivity.
  e=energy.cpu().numpy();sc=score.cpu().numpy()
  order=np.argsort(e);pool=np.array([i for i in order if i not in excluded and sc[i]<=np.median(sc)])
  for idx in ids.tolist():
   candidates=pool[np.argsort(np.abs(np.log(e[pool]+1e-8)-np.log(e[idx]+1e-8)))[:16]]
   pick=int(rng.choice(candidates));controls.append(pick);pool=pool[pool!=pick]
  controls=np.array(controls,dtype=np.int64)
  mlp=m.model.layers[l].mlp
  for typ,jj in [('selected',ids.cpu().numpy()),('control',controls)]:
   j=torch.tensor(jj,device='cuda')
   arrays[f'{l}_{typ}_ids']=jj
   arrays[f'{l}_{typ}_g']=mlp.gate_proj.weight[j].detach().float().cpu().numpy()
   arrays[f'{l}_{typ}_u']=mlp.up_proj.weight[j].detach().float().cpu().numpy()
   arrays[f'{l}_{typ}_w']=mlp.down_proj.weight[:,j].detach().float().cpu().numpy()
   arrays[f'{l}_{typ}_mean']=mean[j].cpu().numpy()
  arrays[f'{l}_score']=sc;arrays[f'{l}_code_abs']=ea.cpu().numpy();arrays[f'{l}_copy_abs']=eb.cpu().numpy()
  records.append({'layer':l,'selected':ids.tolist(),'matched_control':controls.tolist(),'mean_selectivity_selected':float(score[ids].mean()),'mean_selectivity_control':float(score[torch.tensor(controls,device='cuda')].mean()),'mean_energy_selected':float(energy[ids].mean()),'mean_energy_control':float(energy[torch.tensor(controls,device='cuda')].mean()),'profile_tokens_code':a['n'],'profile_tokens_copy':b['n']})
 atomic_npz(RUN/'teacher_neurons.npz',**arrays)
 put('teacher_profile.json',{'records':records,'profile_examples':len(examples),'rank':'(mean_abs_code - mean_abs_copy)/(sum + eps) * sqrt(mean contribution energy); no gradient attribution in pilot','sha256':digest(RUN/'teacher_neurons.npz')})
 return arrays
@contextmanager
def ablate(m,arr,kind):
 handles=[]
 for l,s in P['layers']:
  j=torch.tensor(arr[f'{l}_{kind}_ids'],device='cuda',dtype=torch.long)
  mean=torch.tensor(arr[f'{l}_{kind}_mean'],device='cuda',dtype=torch.bfloat16)
  def hook(_m,args,j=j,mean=mean):
   z=args[0].clone();z[...,j]=mean.to(z.dtype);return (z,)+args[1:]
  handles.append(m.model.layers[l].mlp.down_proj.register_forward_pre_hook(hook))
 try:yield
 finally:
  for h in handles:h.remove()
def capture(m,t,specs,layers,name):
 X={l:[] for l in layers};O={l:[] for l in layers};hooks=[];ctx={}
 for l in layers:
  def pre(_m,args,l=l):X[l].append(args[0][0,ctx['pos']].detach().float().cpu().numpy())
  def post(_m,args,out,l=l):O[l].append(out[0,ctx['pos']].detach().float().cpu().numpy())
  mlp=m.model.layers[l].mlp
  hooks.extend([mlp.register_forward_pre_hook(pre),mlp.register_forward_hook(post)])
 try:
  with torch.inference_mode():
   for i,e in enumerate(specs):
    if 'raw' in e:
     ids=t.encode(e['raw'],add_special_tokens=False)[:192]
    else:
     z=seq(m,t,e['prompt'],e['target']);assert z is not None,e['id'];ids,start=z
    assert ids==e['ids'],('token mismatch',e['id'])
    ctx['pos']=np.array(e['positions'])
    m.model(input_ids=torch.tensor([ids],device='cuda'),use_cache=False)
    if (i+1)%80==0:say(stage='capture_alignment',role=name,done=i+1,total=len(specs))
 finally:
  for h in hooks:h.remove()
 arr={}
 for l in layers:
  arr[f'X{l}']=np.concatenate(X[l]);arr[f'O{l}']=np.concatenate(O[l])
 assert all(np.isfinite(x).all() for x in arr.values())
 atomic_npz(RUN/(name+'_alignment.npz'),**arr)
 put(name+'_alignment_receipt.json',{'rows':len(next(iter(arr.values()))),'sequences':len(specs),'sha256':digest(RUN/(name+'_alignment.npz'))})
 return arr
def build_specs(m,t,examples):
 result=[]
 for i,e in enumerate(examples):
  for domain in ('code','copy'):
   p=e['prompt'] if domain=='code' else copy_prompt(e['target'])
   ids,start=seq(m,t,p,e['target'])
   result.append({'id':e['id'],'domain':domain,'prompt':p,'target':e['target'],'ids':ids,'positions':positions(ids,start,16).tolist(),'fit':i%5!=0})
 for i,e in enumerate(split('anchors')):
  if 'raw' in e:
   ids=t.encode(e['raw'],add_special_tokens=False)[:192]
   if not ids:continue
   result.append({'id':'raw'+str(i),'domain':'anchor','raw':e['raw'],'ids':ids,'positions':np.unique(np.linspace(0,len(ids)-1,12,dtype=int)).tolist(),'fit':i%5!=0})
  else:
   z=seq(m,t,e['prompt'],e['answer'])
   if z is None:continue
   ids,start=z
   result.append({'id':'qa'+str(i),'domain':'anchor','prompt':e['prompt'],'target':e['answer'],'ids':ids,'positions':np.unique(np.linspace(0,len(ids)-1,12,dtype=int)).tolist(),'fit':i%5!=0})
 return result
def main():
 seed();start=time.monotonic()
 put('run_info.json',{'gpu':torch.cuda.get_device_name(0),'visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),'torch':torch.__version__,'protocol_sha256':digest(R/'protocol.json'),'model_hashes':integrity()})
 train=split('train');causal=split('causal_dev');val=split('validation')
 m,t=load('teacher4b')
 # Vocabulary identity is verified before any cross-model map.
 from transformers import AutoTokenizer
 studenttok=AutoTokenizer.from_pretrained(V/'models/student08b',local_files_only=True,trust_remote_code=False)
 assert t.get_vocab()==studenttok.get_vocab(),'token vocab mapping mismatch'
 del studenttok
 tr=evaluate(m,t,train,'teacher_train')
 ce=evaluate(m,t,causal,'teacher_causal_base')
 evaluate(m,t,val,'teacher_validation')
 examples=passing(train,tr,m,t)
 assert len(examples)>=24,'insufficient verified teacher solutions'
 put('verified_teacher_solutions.json',examples)
 rng=random.Random(P['seed']);rng.shuffle(examples);profile_set=examples[:min(120,len(examples))]
 arr=profile(m,t,profile_set)
 causal_examples=passing(causal,ce,m,t)
 assert causal_examples,'teacher did not solve any causal probe'
 before={'pass':ce['passed'],'code':nll(m,t,causal_examples),'copy':nll(m,t,causal_examples,copy=True)}
 comparisons={'baseline':before}
 for kind in ('selected','control'):
  with ablate(m,arr,kind):
   r=evaluate(m,t,causal,'teacher_causal_'+kind)
   comparisons[kind]={'pass':r['passed'],'code':nll(m,t,causal_examples),'copy':nll(m,t,causal_examples,copy=True)}
 # Identical batch context for rescue (first full batch).
 rescue_rows=causal[:P['batch_size']]
 replay=generate(m,t,[r['prompt'] for r in rescue_rows])
 expected=[p['raw'] for p in ce['predictions'][:len(rescue_rows)]]
 rescue=sum(x==y for x,y in zip(replay,expected))
 a,b,c=[comparisons[k] for k in ('baseline','selected','control')]
 code_inc=b['code']['ce']-a['code']['ce'];copy_inc=b['copy']['ce']-a['copy']['ce']
 gates={'pass_drop_vs_baseline':b['pass']<a['pass'],'pass_drop_vs_control':b['pass']<c['pass'],'code_ce_increase':code_inc>0,'specificity_vs_copy':code_inc>copy_inc,'code_ce_increase_vs_control':b['code']['ce']>c['code']['ce'],'rescue_exact':rescue==len(replay)}
 put('causal_report.json',{'comparisons':comparisons,'gates':gates,'causal_gate_passed':all(gates.values()),'rescue':{'exact':rescue,'n':len(replay)},'code_dev_verified':len(causal_examples),'diagnostic_only_if_failed':True})
 say(stage='causal_complete',comparisons=comparisons,gates=gates)
 specs=build_specs(m,t,profile_set)
 put('alignment_specs.json',specs)
 capture(m,t,specs,[a for a,b in P['layers']],'teacher')
 put('teacher_stage.json',{'complete':True,'train_verified':len(examples),'causal_report_sha256':digest(RUN/'causal_report.json'),'teacher_peak_mib':torch.cuda.max_memory_allocated()/2**20,'seconds':round(time.monotonic()-start,2)})
 say(stage='teacher_stage_done',verified=len(examples),seconds=round(time.monotonic()-start,2))
if __name__=='__main__':main()
