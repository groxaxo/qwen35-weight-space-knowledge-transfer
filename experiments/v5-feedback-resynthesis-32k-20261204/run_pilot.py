"""One-GPU development experiment. Public selection freezes before hidden scoring."""
from pilot_common import *
from controller import *
from collections import defaultdict
import contextlib,concurrent.futures
GENERATION_BUDGET=int(P['generation_budget'])
TOTAL_GENERATION_CAP=int(P['workflow']['total_generation_cap'])
assert GENERATION_BUDGET==P['max_answer_tokens']==P['workflow']['max_new_tokens']
assert TOTAL_GENERATION_CAP==P['workflow']['max_candidates']*GENERATION_BUDGET
def sha(p):return digest(p)
def generation(m,t,items,sample=False):
 # Per-task isolated RNG for the sampled path. Greedy factorial uses identical
 # batches and order across arms. Raw generations are persisted before grading.
 if sample:assert len(items)==1
 ids=[old.chat(t,x['prompt']) for x in items]
 assert all(len(x)<=4096 for x in ids)
 w=max(map(len,ids));pad=t.pad_token_id
 x=torch.tensor([[pad]*(w-len(z))+z for z in ids],device='cuda',dtype=torch.long)
 mask=torch.tensor([[0]*(w-len(z))+[1]*len(z) for z in ids],device='cuda',dtype=torch.long)
 args={'do_sample':sample,'num_beams':1,'max_new_tokens':GENERATION_BUDGET,'use_cache':True,'logits_to_keep':1,'pad_token_id':pad}
 if sample:args.update(temperature=.6,top_p=.95,top_k=20)
 eos=m.generation_config.eos_token_id
 if eos is None:eos=t.eos_token_id
 stops=set(eos if isinstance(eos,list) else [eos])
 torch.cuda.synchronize();start=time.monotonic()
 with torch.random.fork_rng(devices=[0]) if sample else contextlib.nullcontext():
  if sample:torch.manual_seed(items[0]['seed'])
  with torch.inference_mode():y=m.generate(input_ids=x,attention_mask=mask,**args)
  torch.cuda.synchronize()
 dt=time.monotonic()-start;out=[]
 for i,item in enumerate(items):
  a=y[i,w:].tolist();j=next((k+1 for k,z in enumerate(a) if z in stops),len(a))
  a=a[:j];reason='eos' if a and a[-1] in stops else ('token_cap' if len(a)==GENERATION_BUDGET else 'other_stop')
  raw=t.decode(a,skip_special_tokens=True).strip()
  out.append({**item,'raw':raw,'raw_sha256':hash_text(raw),'input_tokens':len(ids[i]),'output_tokens':len(a),'stop_reason':reason,'generation_batch_seconds':dt,'generation_batch_size':len(items),'allocated_generation_seconds':dt/len(items),'sampled':sample,'prompt_sha256':hash_text(item['prompt'])})
 for record in out:
  name='generations/'+record['arm']+'__'+record['id']+'__a'+str(record['attempt'])+'.json'
  if (RUN/name).exists():raise FileExistsError('Retained generation exists; explicit verified recovery required: '+name)
  put(name,record)
 return out
def parse_grade(c,g):
 raw=g['raw'];code=None;error=None
 try:
  code=checked(raw,c['signature']);check_signature(code,c['signature'])
 except Exception as e:
  code=None;error=normalize_error(type(e).__name__+': '+str(e))
 r=receipt_from_result(c,raw,code,g['attempt'],BOX)
 r['parse_error']=error;r['raw_sha256']=hash_text(raw)
 assert r['raw_sha256']==g['raw_sha256']
 assert r['candidate_sha256']==hash_text(code if code is not None else raw)
 return {**g,'code':code,'receipt':r}
def ensure_public(c,g):
 a=parse_grade(c,g)
 if a['receipt']['infrastructure']:raise RuntimeError('Unresolved infrastructure: '+c['id'])
 return a
def prompt_with_budget(t,c,prior=None,rec=None,history=()):
 p=build_prompt(c,prior,rec,history)
 if rec is not None:
  rendered=render(c,rec,history)
  assert len(t.encode(rendered,add_special_tokens=False))<=768,(c['id'],'feedback budget exceeded')
 assert len(old.chat(t,p))<=4096
 return p
def cache_path(name):return RUN/(name+'.json')
def save_raw(name,rows):
 put(name+'.json',{'n':len(rows),'rows':rows})
def make_item(c,p,arm,attempt,seed=None):
 return {'id':c['id'],'arm':arm,'attempt':attempt,'prompt':p,'seed':seed}
def factorial(m,t,pubs,refs,external,role,arms=None):
 result={};lookup={c['id']:c for c in pubs}
 for present,feedback in (arms or [(False,False),(False,True),(True,False),(True,True)]):
  arm=f'{role}_factorial_'+('anchored' if present else 'fresh')+'_'+('feedback' if feedback else 'none')
  gens=[]
  for c in pubs:
   r=external[c['id']]
   if feedback:assert r['candidate_sha256']==hash_text(refs[c['id']]['faulty'])
   p=prompt_with_budget(t,c,refs[c['id']]['faulty'] if present else None,r if feedback else None)
   gens.append(make_item(c,p,arm,1))
  rows=[]
  for i in range(0,len(gens),4):
   g=generation(m,t,gens[i:i+4]);rows.extend(g);save_raw(arm+'_raw',rows)
  with concurrent.futures.ThreadPoolExecutor(max_workers=4) as e:
   scored=list(e.map(lambda g:ensure_public(lookup[g['id']],g),rows))
  put(arm+'.json',{'complete':True,'rows':scored})
  result[arm]=[{'id':r['id'],'selected':r,'attempts':[r]} for r in scored]
  say(stage='factorial_public',arm=arm,n=len(scored),passed=sum(r['receipt']['passed'] for r in scored),seconds=round(sum(r['allocated_generation_seconds'] for r in scored),2))
 return result
def workflow(m,t,pubs,role):
 # Both policies share initial raw output for identical prompt and seed.
 # Later no-feedback samples remain independent of execution results except
 # public-only early stopping and candidate selection.
 arms={role+'_workflow_feedback':[],role+'_workflow_restart':[]}
 for c in pubs:
  p=prompt_with_budget(t,c)
  g=generation(m,t,[make_item(c,p,role+'_shared_initial',1,seed_for(c['id'],1))],True)[0]
  put(role+'_current_raw.json',g)
  first=ensure_public(c,g)
  for name in arms:
   history=[dict(first,arm=name,shared_initial=True)]
   for a in range(2,P['workflow']['max_candidates']+1):
    if history[-1]['receipt']['passed']:break
    last=history[-1];rr=last['receipt']
    assert rr['candidate_sha256']==hash_text(last['code'] if last['code'] is not None else last['raw'])
    feedback=name.endswith('_feedback')
    prompt=prompt_with_budget(t,c,rec=rr if feedback else None,history=[x['receipt'] for x in history[:-1]])
    g=generation(m,t,[make_item(c,prompt,name,a,seed_for(c['id'],a))],True)[0]
    put(role+'_current_raw.json',g)
    history.append(ensure_public(c,g))
   chosen=choose([x['receipt'] for x in history]);sel=next(x for x in history if x['attempt']==chosen['attempt'])
   assert len(history)<=P['workflow']['max_candidates'] and sum(x['output_tokens'] for x in history)<=TOTAL_GENERATION_CAP
   assert sel['receipt']==chosen
   arms[name].append({'id':c['id'],'selected':sel,'attempts':history})
   put(name+'.json',{'complete':len(arms[name])==len(pubs),'rows':arms[name]})
  say(stage='workflow_public',role=role,done=len(arms[role+'_workflow_feedback']),total=len(pubs),feedback_pass=sum(x['selected']['receipt']['passed'] for x in arms[role+'_workflow_feedback']),restart_pass=sum(x['selected']['receipt']['passed'] for x in arms[role+'_workflow_restart']))
 return arms
def final_grade(c,selected,hidden):
 # Only selected candidates are graded; no hidden data is ever fed to model.
 if selected['code'] is None:return {'passed':False,'reason':'parse_or_policy','receipt':None}
 hc=dict(c,public=hidden)
 r=receipt_from_result(hc,selected['raw'],selected['code'],selected['attempt'],BOX)
 if r['infrastructure']:raise RuntimeError('Unresolved withheld grading '+c['id'])
 return {'passed':bool(selected['receipt']['passed'] and r['passed']),'hidden_passed':r['passed'],'receipt':r}
def paired_report(a,b):
 a={r['id']:r['passed'] for r in a};b={r['id']:r['passed'] for r in b};assert set(a)==set(b)
 d=np.array([int(b[k])-int(a[k]) for k in a]);rng=np.random.default_rng(P['seed'])
 boot=d[rng.integers(0,len(d),size=(10000,len(d)))].mean(1)
 w=int((d>0).sum());l=int((d<0).sum());n=w+l
 p=min(1.,2*sum(math.comb(n,i) for i in range(min(w,l)+1))/2**n) if n else 1.
 return {'wins':w,'losses':l,'ties':len(d)-n,'delta_pp':float(d.mean()*100),'ci95_pp':(np.quantile(boot,[.025,.975])*100).tolist(),'exact_mcnemar_p':p}
def metrics(rows):
 h=[a for r in rows for a in r['attempts']]
 return {'n':len(rows),'passed':sum(r['passed'] for r in rows),'public_passed':sum(r['selected']['receipt']['passed'] for r in rows),'public_pass_hidden_fail':sum(r['selected']['receipt']['passed'] and not r['passed'] for r in rows),'selected_parse_failure':sum(not r['selected']['receipt']['code_valid'] for r in rows),'candidate_resource_failures':sum(x['receipt']['resource'] is not None for x in h),'attempts':len(h),'input_tokens':sum(x['input_tokens'] for x in h),'output_tokens':sum(x['output_tokens'] for x in h),'allocated_generation_seconds':round(sum(x['allocated_generation_seconds'] for x in h),3),'first_attempt_public_pass':sum(r['attempts'][0]['receipt']['passed'] for r in rows),'max_attempts':max(len(r['attempts']) for r in rows),'token_cap_candidates':sum(x['stop_reason']=='token_cap' for x in h),'eos_candidates':sum(x['stop_reason']=='eos' for x in h),'max_output_tokens':max(x['output_tokens'] for x in h)}
def main():
 seed();start=time.monotonic()
 assert os.environ.get('CUDA_VISIBLE_DEVICES') is not None
 assert not (RUN/'FINAL_REPORT.json').exists()
 before=integrity()
 for n,h in P['source_hashes'].items():assert sha(R/n)==h,n
 for n in ('public_contracts','reference_candidates'):
  assert sha(R/(n+'.json'))==P['data_sha256'][n]
 pubs=read_json(R/'public_contracts.json');refs=read_json(R/'reference_candidates.json')
 external={x['id']:x['faulty_public'] for x in read_json(RUN/'preflight.json')}
 assert len(pubs)==20
 (RUN/'generations').mkdir(exist_ok=True)
 put('run_info.json',{'model_hashes':before,'gpu':torch.cuda.get_device_name(0),'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),'protocol_sha256':sha(R/'protocol.json'),'runner_sha256':sha(R/'run_pilot.py'),'torch':torch.__version__})
 allarms={}
 m,t=load('student08b')
 assert getattr(m.config,'max_position_embeddings',0)>=P['workflow']['input_cap']+GENERATION_BUDGET
 original_last=old.snapshot(m)
 original_hash={k:old.wsha(v) for k,v in original_last.items()}
 for role in ('original','v5'):
  if role=='v5':apply_v5(m)
  checkpoint_hash={k:old.wsha(v) for k,v in old.snapshot(m).items()}
  allarms.update(factorial(m,t,pubs,refs,external,role))
  allarms.update(workflow(m,t,pubs,role))
  assert {k:old.wsha(v) for k,v in old.snapshot(m).items()}==checkpoint_hash
  put(role+'_checkpoint_receipt.json',{'weights_unchanged_during_eval':True,'last_layer_mlp_hashes':checkpoint_hash})
 assert old.apply(m,original_last)==original_hash
 del m,t,original_last;clear()
 m,t=load('teacher4b')
 assert getattr(m.config,'max_position_embeddings',0)>=P['workflow']['input_cap']+GENERATION_BUDGET
 allarms.update(factorial(m,t,pubs,refs,external,'teacher',[(False,True)]))
 del m,t;clear()
 # Freeze exact public selections and histories for every arm before opening
 # the withheld grading file in this runner. Preflight only graded references.
 selected={k:[{'id':r['id'],'attempt':r['selected']['attempt'],'candidate_sha256':r['selected']['receipt']['candidate_sha256'],'raw_sha256':r['selected']['raw_sha256'],'public_receipt_sha256':hash_obj(r['selected']['receipt'])} for r in v] for k,v in allarms.items()}
 put('frozen_public_selection.json',{'arms':selected,'protocol_sha256':sha(R/'protocol.json'),'withheld_sha256':P['data_sha256']['withheld_grading'],'selected_before_withheld_scoring':True})
 assert sha(R/'withheld_grading.json')==P['data_sha256']['withheld_grading']
 hidden=read_json(R/'withheld_grading.json');lookup={c['id']:c for c in pubs}
 final={}
 for name,rows in allarms.items():
  def grade_selected(r):
   c=lookup[r['id']];g=final_grade(c,r['selected'],hidden[r['id']])
   return {**r,**g}
  with concurrent.futures.ThreadPoolExecutor(max_workers=4) as e:out=list(e.map(grade_selected,rows))
  final[name]=out;put(name+'_final.json',{'complete':True,'metrics':metrics(out),'rows':out})
  say(stage='withheld_scored',arm=name,**metrics(out))
 compares={}
 for role in ('original','v5'):
  compares[role+'_feedback_vs_restart']=paired_report(final[role+'_workflow_restart'],final[role+'_workflow_feedback'])
  compares[role+'_fresh_feedback_effect']=paired_report(final[role+'_factorial_fresh_none'],final[role+'_factorial_fresh_feedback'])
  compares[role+'_fresh_vs_anchored_feedback']=paired_report(final[role+'_factorial_anchored_feedback'],final[role+'_factorial_fresh_feedback'])
 compares['v5_vs_original_workflow']=paired_report(final['original_workflow_feedback'],final['v5_workflow_feedback'])
 q=compares['v5_feedback_vs_restart'];report={'complete':True,'scope':P['scope'],'n_families':len(pubs),'arms':{k:metrics(v) for k,v in final.items()},'paired':compares,'development_signal_only':bool(q['delta_pp']>=5 and q['ci95_pp'][0]>0),'promote':False,'weight_patch_written':False,'original_checkpoints_unchanged':integrity()==before,'v5_protected':True,'generation_budget':GENERATION_BUDGET,'total_generation_cap':TOTAL_GENERATION_CAP,'public_selection_sha256':sha(RUN/'frozen_public_selection.json'),'runtime_seconds':round(time.monotonic()-start,2),'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,'limitations':['Same20 hand-authored development task families as512-token pilot, not representative or independent confirmation','Exact typed result tests do not guarantee general correctness; same seven fixed cases per family','No prior faulty code in main resynthesis path, common first sampled candidate reused for paired policies','No new native contextual WSP target, no additional weight edit or donor mapping','No claim of equal actual compute; generation batch time allocated per candidate, shared initial work counted logically in both policies','Original V11 reserved final set not accessed']}
 put('FINAL_REPORT.json',report);say(stage='FINAL',**report)
if __name__=='__main__':main()
