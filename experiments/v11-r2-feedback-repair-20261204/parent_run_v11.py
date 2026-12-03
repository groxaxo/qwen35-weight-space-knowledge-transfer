from pilot_common import *
from contextlib import contextmanager
from collections import defaultdict
def repair(row,code):
 return row['prompt']+'\n\nA proposed implementation is shown below. Review it against the specification and correct any mistakes. Return the complete corrected function, even if the proposed implementation already satisfies the requirements.\n'+code_text(code)
def mod(m,l,kind):
 block=m.model.layers[l]
 return block.mlp if kind=='mlp' else block.self_attn
def first(out):return out[0] if isinstance(out,tuple) else out
def replace(out,new):return (new,)+out[1:] if isinstance(out,tuple) else new
def cluster_ci(x):
 x=np.asarray(x,dtype=float)
 rng=np.random.default_rng(P['seed'])
 b=x[rng.integers(0,len(x),size=(4000,len(x)))].mean(1)
 return {'mean':float(x.mean()),'ci95':np.quantile(b,[.025,.975]).tolist(),'n':len(x)}
def make_seq(m,t,row,good):
 q=old.chat(t,repair(row,row['good'] if good else row['bad']))
 a=t.encode(code_text(row['good']),add_special_tokens=False)+[old.eos_id(m,t)]
 if len(a)>257: return None
 pos=np.unique(np.linspace(len(q)-1,len(q)+len(a)-2,min(12,len(a)),dtype=int))
 return q+a,len(q),pos
def capture(m,t,rows,role):
 ls=[a if role=='teacher' else b for a,b in P['layers']]
 keys=[(l,k) for l in ls for k in P['circuit_types']]
 data={f'{l}_{k}':[] for l,k in keys}
 records=[];ctx={}
 hs=[]
 for l,k in keys:
  def hook(_m,args,out,l=l,k=k):
   z=first(out)
   ctx['buffers'][f'{l}_{k}']=z[0,ctx['pos']].detach().float().cpu().numpy()
  hs.append(mod(m,l,k).register_forward_hook(hook))
 try:
  with torch.inference_mode():
   for i,r in enumerate(rows):
    sides=[]
    for good in (True,False):
     v=make_seq(m,t,r,good)
     if v is None:break
     ids,start,pos=v;ctx.update(pos=pos,buffers={})
     m.model(input_ids=torch.tensor([ids],device='cuda'),use_cache=False)
     assert len(ctx['buffers'])==len(keys)
     sides.append((ids,start,pos,ctx['buffers']))
    if len(sides)!=2:continue
    a,b=sides
    assert [a[0][j+1] for j in a[2]]==[b[0][j+1] for j in b[2]]
    for name in data:data[name].append(a[3][name]-b[3][name])
    records.append({'id':r['id'],'positions':len(a[2]),'fit':r['fit']})
 finally:
  for h in hs:h.remove()
 assert len(records)==len(rows),'overlong target in previously verified pair'
 for k in data:data[k]=np.concatenate(data[k])
 atomic_npz(RUN/(role+'_contrasts.npz'),**data)
 put(role+'_capture.json',{'records':records,'sha256':digest(RUN/(role+'_contrasts.npz'))})
 say(stage='capture',role=role,rows=len(rows),tokens=len(next(iter(data.values()))))
 return data,records
@contextmanager
def inject(m,layer,kind,vec,dose,start=None):
 if vec is None:yield;return
 v=torch.as_tensor(vec,device='cuda',dtype=torch.bfloat16)*dose
 def hook(_m,args,out):
  z=first(out);zz=z.clone()
  # During generation, only final prompt token and then each current token.
  # For teacher-forced causal probe, intervene from final prompt token onward.
  pos=z.shape[1]-1 if start is None else start
  zz[:,pos:,:]+=v.to(z.dtype)
  return replace(out,zz)
 h=mod(m,layer,kind).register_forward_hook(hook)
 try:yield
 finally:h.remove()
def ce_task(m,t,row,l,k,v=None,dose=1):
 ids,start,pos=make_seq(m,t,row,False)
 x=torch.tensor([ids],device='cuda');ix=torch.tensor(pos,device='cuda')
 with torch.inference_mode(),inject(m,l,k,v,dose,start-1):
  z=m(input_ids=x,use_cache=False,logits_to_keep=ix).logits[0].float()
  return float(F.cross_entropy(z,x[0,ix+1]))
def tf(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
def normal(v,n):
 return v*(n/max(float(np.linalg.norm(v)),1e-8))
def teacher_probe(m,t,rows,data,records):
 isfit=np.array([r['fit'] for r in records for _ in range(r['positions'])])
 fit=[r for r in rows if r['fit']];hold=[r for r in rows if not r['fit']]
 base_fit=np.array([ce_task(m,t,r,31,'mlp') for r in fit])
 base_hold=np.array([ce_task(m,t,r,31,'mlp') for r in hold])
 candidates=[];rng=np.random.default_rng(P['seed'])
 for l,s in P['layers']:
  for k in P['circuit_types']:
   key=f'{l}_{k}';v=data[key][isfit].mean(0)
   n=float(np.linalg.norm(v));random=normal(rng.normal(size=v.shape).astype(np.float32),n)
   # Fit-only screening; no reuse of held-out probe to choose layer or dose.
   for dose in P['doses']:
    ce=np.array([ce_task(m,t,r,l,k,v,dose) for r in fit])
    cr=np.array([ce_task(m,t,r,l,k,random,dose) for r in fit])
    rec={'teacher_layer':l,'student_layer':s,'kind':k,'dose':dose,'fit_gain':float((base_fit-ce).mean()),'fit_vs_random':float((cr-ce).mean()),'norm':n}
    candidates.append((rec,v,random))
    say(stage='teacher_fit',**rec)
 # Rank fixed by fit-only CE versus both baselines. Exactly one held-out candidate.
 rec,v,random=max(candidates,key=lambda q:min(q[0]['fit_gain'],q[0]['fit_vs_random']))
 l,s,k,dose=rec['teacher_layer'],rec['student_layer'],rec['kind'],rec['dose']
 ce=np.array([ce_task(m,t,r,l,k,v,dose) for r in hold])
 cr=np.array([ce_task(m,t,r,l,k,random,dose) for r in hold])
 a=cluster_ci(base_hold-ce);b=cluster_ci(cr-ce)
 gate=a['ci95'][0]>0 and b['ci95'][0]>0
 result={'selected':rec,'fit_candidates':[c[0] for c in candidates],'holdout_gain':a,'holdout_vs_random':b,'prefix_gate':bool(gate),'heldout_task_ids':[r['id'] for r in hold],'base_ce':base_hold.tolist(),'intervention_ce':ce.tolist(),'random_ce':cr.tolist(),'scope':'training-only correct-solution prefixes; clean/buggy prompt contrast; not an executable gain or isolated circuit proof'}
 put('teacher_gate.json',result)
 atomic_npz(RUN/'teacher_direction.npz',direction=v,random=random)
 say(stage='teacher_gate',**{k:v for k,v in result.items() if k not in ('fit_candidates','heldout_task_ids','base_ce','intervention_ce','random_ce')})
 return result
def learn_map(td,sd,fit,teacher_dir):
 # Fit raw contrast vectors to one another, not ordinary hidden geometry.
 # Dual ridge on <=384 training rows, with no intercept.
 a=tf(td[fit]);b=tf(sd[fit]);q=tf(teacher_dir)
 gram=a@a.T/len(a);ridge=max(1e-5,float(gram.diag().mean())*.05);gram.diagonal().add_(ridge)
 coef=torch.linalg.solve(gram,b)
 pred=(tf(td[~fit])@a.T/len(a))@coef
 actual=tf(sd[~fit])
 err=float((pred-actual).norm()/actual.norm().clamp_min(1e-8))
 cos=float(F.cosine_similarity(pred,actual,dim=1).mean())
 v=((q@a.T/len(a))@coef).cpu().numpy()
 return v,{'relative_error':err,'mean_cosine':cos,'ridge':ridge,'fit_tokens':int(fit.sum()),'holdout_tokens':int((~fit).sum()),'mapped_norm':float(np.linalg.norm(v))}
def repair_cohort(m,t,rows,name):
 a=evaluate(m,t,rows,name+'_initial')
 d={x['id']:x for x in a['predictions']}
 result=[]
 for r in rows:
  x=d[r['id']]
  if not x['passed'] and x.get('code') and x.get('receipt',{}).get('results') and any(not z['passed'] for z in x['receipt']['results']):
   result.append(dict(r,prompt=repair(r,x['code']),initial_code=x['code']))
 put(name+'_repair_cohort.json',{'initial_passed':a['passed'],'total':len(rows),'eligible':len(result),'cases':result})
 return result
def paired(a,b):
 p={x['id']:x['passed'] for x in a['predictions']};q={x['id']:x['passed'] for x in b['predictions']}
 assert set(p)==set(q)
 d=np.array([int(q[k])-int(p[k]) for k in p])
 return {'recovered':int((d>0).sum()),'regressed':int((d<0).sum()),'delta':int(d.sum()),'ci95':cluster_ci(d)['ci95']}
def capture_features(m,t,rows,layer,kind):
 # Down/output projection inputs measured on repair prefixes and V5 anchors.
 # Used only after a successful intervention; fitting on calibration, never dev.
 target=mod(m,layer,kind).down_proj if kind=='mlp' else mod(m,layer,kind).o_proj
 xs=[];ys=[];ctx={}
 def hook(_m,args):xs.append(args[0][0,ctx['pos']].detach().float().cpu().numpy());ys.extend([ctx['want']]*len(ctx['pos']))
 h=target.register_forward_pre_hook(hook)
 try:
  with torch.inference_mode():
   for row in rows:
    ids,start,pos=make_seq(m,t,row,False)
    ctx.update(pos=pos,want=1);m.model(input_ids=torch.tensor([ids],device='cuda'),use_cache=False)
    pp=np.unique(np.linspace(0,start-2,8,dtype=int));ctx.update(pos=pp,want=0);m.model(input_ids=torch.tensor([ids],device='cuda'),use_cache=False)
   for a in read_json(Path(os.environ.get('CCNT_ANCHORS', str(R.parent/'v6-causal-coding-neuron-transfer-20261203'/'anchors.json')))):
    if 'raw' in a:ids=t.encode(a['raw'],add_special_tokens=False)[:160]
    else:
     q=old.chat(t,a['prompt']);ids=q+t.encode(a['answer'],add_special_tokens=False)[:32]
    if not ids:continue
    ctx.update(pos=np.unique(np.linspace(0,len(ids)-1,min(8,len(ids)),dtype=int)),want=0)
    m.model(input_ids=torch.tensor([ids],device='cuda'),use_cache=False)
 finally:h.remove()
 return target,tf(np.concatenate(xs)),torch.tensor(ys,device='cuda',dtype=torch.bool)
def fit_write(m,t,rows,l,k,vec):
 layer,x,edit=capture_features(m,t,rows,l,k);base=layer.weight.detach().clone()
 # Sparse additive output-column write. No gate/up replacement, native
 # contribution is retained exactly, so fit only desired residual addition.
 # Choose columns with activity contrast normalized by anchor energy.
 act=x[edit].abs().mean(0);anc=x[~edit].abs().mean(0)
 score=act/(anc+.01*anc.mean().clamp_min(1e-5))
 j=score.argsort(descending=True,stable=True)[:min(64,len(score))]
 a=x[:,j];weights=torch.where(edit,torch.ones_like(edit,dtype=torch.float32),torch.full_like(edit,8,dtype=torch.float32));weights/=weights.sum()
 scale=(a.square()*weights[:,None]).sum(0).sqrt().clamp_min(1e-4)
 z=a/scale;cov=z.T@(z*weights[:,None]);cov.diagonal().add_(.05)
 y=edit.float()[:,None]*tf(vec)[None,:]
 d=torch.linalg.solve(cov,z.T@(y*weights[:,None]))/scale[:,None]
 lim=torch.maximum(base[:,j].float().norm(dim=0)*.5,base.float().norm(dim=0).median()*.25)
 d=d*torch.minimum(torch.ones_like(lim),lim/d.norm(dim=1).clamp_min(1e-8))[:,None]
 new=(base[:,j].float()+d.T).to(torch.bfloat16)
 realized=new.float()-base[:,j].float()
 err=float((a[edit]@realized.T-y[edit]).norm()/y[edit].norm().clamp_min(1e-8))
 drift=float((a[~edit]@realized.T).square().mean().sqrt())
 atomic_npz(RUN/'write_patch.npz',layer=np.array(l),kind=np.array(k),columns=j.cpu().numpy(),values=new.float().cpu().numpy())
 with torch.no_grad():layer.weight[:,j]=new
 return layer,base,{'columns':len(j),'fit_relative_error':err,'anchor_shift_rms':drift,'sha256':digest(RUN/'write_patch.npz')}
def main():
 seed();start=time.monotonic();before=integrity()
 put('run_info.json',{'gpu':torch.cuda.get_device_name(0),'visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),'model_hashes':before,'protocol_sha256':digest(R/'protocol.json')})
 fit=[dict(x,fit=True) for x in split('fit')];hold=[dict(x,fit=False) for x in split('causal_holdout')];rows=fit+hold
 m,t=load('teacher4b')
 from transformers import AutoTokenizer
 st=AutoTokenizer.from_pretrained(V/'models/student08b',local_files_only=True,trust_remote_code=False)
 assert st.get_vocab()==t.get_vocab()
 for row in rows:
  for good in (True,False):
   assert old.chat(st,repair(row,row['good'] if good else row['bad']))==old.chat(t,repair(row,row['good'] if good else row['bad']))
 del st
 td,tr=capture(m,t,rows,'teacher');gate=teacher_probe(m,t,rows,td,tr)
 del m,t;clear()
 m,t=load('student08b');apply_v5(m)
 sd,sr=capture(m,t,rows,'student');assert tr==sr
 flag=np.array([r['fit'] for r in tr for _ in range(r['positions'])])
 c=gate['selected'];l,s,k,dose=c['teacher_layer'],c['student_layer'],c['kind'],c['dose']
 v,alignment=learn_map(td[f'{l}_{k}'],sd[f'{s}_{k}'],flag,load_npz(RUN/'teacher_direction.npz')['direction'])
 native=sd[f'{s}_{k}'][flag].mean(0)
 # Same-norm controls, preserve donor mapped direction scale.
 n=float(np.linalg.norm(v));rng=np.random.default_rng(P['seed'])
 native=normal(native,n);random=normal(rng.normal(size=v.shape).astype(np.float32),n)
 atomic_npz(RUN/'student_directions.npz',functional=v,native=native,random=random)
 put('alignment_report.json',alignment);say(stage='alignment',**alignment)
 dev=split('validation');cohort=repair_cohort(m,t,dev,'dev')
 basepres=preserve(m,t,'validation','v5_pres')
 result={}
 if len(cohort)<6:
  put('FINAL_REPORT.json',{'complete':True,'promote':False,'sealed_test_opened':False,'teacher':gate,'alignment':alignment,'repair_cohort':len(cohort),'reason':'too few parsed failed student candidates','model_hashes_unchanged':integrity()==before});return
 base=evaluate(m,t,cohort,'repair_base')
 # A single fixed dose selected before student dev. All arms receive identical
 # failed candidate context. No teacher model or correct code at inference.
 for name,vec in [('functional',v),('native',native),('random',random)]:
  with inject(m,s,k,vec,dose):
   out=evaluate(m,t,cohort,'repair_'+name)
   pr=preserve(m,t,'validation',name+'_pres')
  # Streaming intervention also affects continuation tokens; measure an all-position PPL proxy.
  with inject(m,s,k,vec,dose,start=0):
   pp=old.perplexity(m,t,V/'source_v3/data/generic_validation.jsonl')
  pr['ppl']=pp['ppl'];pr['ppl_tokens']=pp['tokens']
  pr['ppl_policy']='all positions, streaming proxy'
  put(name+'_pres.json',pr)
  b={x['id']:x['correct'] for x in basepres['predictions']};a={x['id']:x['correct'] for x in pr['predictions']}
  lost=[i for i in b if b[i] and not a[i]]
  result[name]={'passed':out['passed'],'total':len(cohort),'paired':paired(base,out),'preservation':pr['correct'],'lost':lost,'ppl':pr['ppl']}
  put('student_interventions.json',{'base':base['passed'],'total':len(cohort),'base_preservation':basepres['correct'],'base_ppl':basepres['ppl'],'arms':result})
  say(stage='student_intervention',arm=name,**result[name])
 f=result['functional']
 qualified=gate['prefix_gate'] and alignment['relative_error']<1 and f['passed']>=base['passed']+2 and f['passed']>max(result['native']['passed'],result['random']['passed']) and not f['lost'] and f['ppl']<=1.05*basepres['ppl']
 # Hooks removed by context manager; verify exact replay of a full batch.
 re=generate(m,t,[x['prompt'] for x in cohort[:P['batch_size']]])
 exact=sum(x==y['raw'] for x,y in zip(re,base['predictions']))
 qualified=bool(qualified and exact==len(re))
 put('selection.json',{'intervention_qualified':qualified,'teacher_prefix_gate':gate['prefix_gate'],'rescue_exact':exact,'rescue_n':len(re),'selected':c,'sealed_test_sha256':P['data_sha256']['sealed_test']})
 write=None;final=None
 if qualified:
  target,orig,wr=fit_write(m,t,fit,s,k,v*dose)
  try:
   w=evaluate(m,t,cohort,'written_dev');p=preserve(m,t,'validation','written_dev_pres')
   b={x['id']:x['correct'] for x in basepres['predictions']};a={x['id']:x['correct'] for x in p['predictions']}
   lost=[i for i in b if b[i] and not a[i]]
   write=dict(wr,passed=w['passed'],preservation=p['correct'],lost=lost,ppl=p['ppl'],qualified=bool(w['passed']>=base['passed']+2 and w['passed']>max(result['native']['passed'],result['random']['passed']) and not lost and p['ppl']<=1.05*basepres['ppl']))
   put('write_gate.json',write)
   if write['qualified']:
    patched=target.weight.detach().clone()
    with torch.no_grad():target.weight.copy_(orig)
    test=repair_cohort(m,t,split('sealed_test'),'test')
    base_test=evaluate(m,t,test,'test_repair_base')
    with inject(m,s,k,v,dose):oracle=evaluate(m,t,test,'test_repair_intervention')
    with torch.no_grad():target.weight.copy_(patched)
    out=evaluate(m,t,test,'test_repair_written')
    final={'n':len(test),'base':base_test['passed'],'intervention':oracle['passed'],'written':out['passed'],'paired':paired(base_test,out)}
  finally:
   with torch.no_grad():target.weight.copy_(orig)
 report={'complete':True,'teacher':gate,'alignment':alignment,'dev':read_json(RUN/'student_interventions.json'),'intervention_qualified':qualified,'write':write,'final':final,'sealed_test_opened':final is not None,'promote':False,'rescue':{'exact':exact,'n':len(re)},'model_hashes_unchanged':integrity()==before,'runtime_s':round(time.monotonic()-start,2),'scope':'Paired same-task correct/failed proposal contexts; no reference code at repair inference; old source training pool fresh ID holdouts, not official benchmark split; narrow function repair diagnostic; teacher prefix likelihood gate, not executable teacher causality. Preservation intervention applies to all prompts including generic text, diagnostic conservative.'}
 put('FINAL_REPORT.json',report);say(stage='FINAL',qualified=qualified,write=write,final=final,runtime_s=report['runtime_s'])
if __name__=='__main__':main()
