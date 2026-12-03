from pilot_common import *
from teacher_stage import capture
from torch import nn
def snapshot(m):
 return {s:{n:getattr(m.model.layers[s].mlp,n).weight.detach().cpu().clone() for n in ('gate_proj','up_proj','down_proj')} for l,s in P['layers']}
def weight_hashes(base):return {str(s):{n:old.wsha(x) for n,x in d.items()} for s,d in base.items()}
def patch_arrays(p):
 return load_npz(p) if isinstance(p,(Path,str)) else p
def apply(m,base,patch=None):
 patch=patch_arrays(patch) if patch is not None else None
 with torch.no_grad():
  for l,s in P['layers']:
   q=m.model.layers[s].mlp
   for n,w in base[s].items():getattr(q,n).weight.copy_(w.to('cuda'))
   if patch is None:continue
   j=torch.tensor(patch[f'{s}_ids'],device='cuda',dtype=torch.long)
   assert len(set(j.tolist()))==len(j)
   q.gate_proj.weight[j]=torch.tensor(patch[f'{s}_g'],device='cuda',dtype=torch.bfloat16)
   q.up_proj.weight[j]=torch.tensor(patch[f'{s}_u'],device='cuda',dtype=torch.bfloat16)
   q.down_proj.weight[:,j]=torch.tensor(patch[f'{s}_w'],device='cuda',dtype=torch.bfloat16)
 return weight_hashes(snapshot(m))
def activation(x,g,u):
 return (F.silu(F.linear(x.to(torch.bfloat16),g.to(torch.bfloat16)))*F.linear(x.to(torch.bfloat16),u.to(torch.bfloat16))).float()
def tf(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
def caprows(x,cap):
 return x*torch.minimum(torch.ones_like(cap),cap/x.norm(dim=1).clamp_min(1e-8))[:,None]
def fit_map(x,y,fit):
 # No intercept: valid for the native biasless gate/up and residual projections.
 xx=x[fit];yy=y[fit];n=len(xx)
 gram=(xx.T@xx)/n
 ridge=max(1e-5,float(gram.diag().mean())*.03)
 gram.diagonal().add_(ridge)
 mat=torch.linalg.solve(gram,(xx.T@yy)/n)
 assert torch.isfinite(mat).all()
 pred=x[~fit]@mat;actual=y[~fit]
 metric={'ridge':ridge,'holdout_relative_rmse':float((pred-actual).norm()/actual.norm().clamp_min(1e-8)),'holdout_mean_cosine':float(F.cosine_similarity(pred,actual,dim=1).mean()),'fit_rows':int(fit.sum()),'holdout_rows':int((~fit).sum())}
 return mat,metric
def caps(base,j):
 return {n:torch.maximum(tf(base[n][j] if n!='down_proj' else base[n][:,j].T).norm(dim=1)*4,tf(base[n] if n!='down_proj' else base[n].T).norm(dim=1).median()*2) for n in ('gate_proj','up_proj','down_proj')}
def fit_values(a,target,weights,prior,lim):
 # Normalize by weighted feature RMS with a nonzero floor, then solve a
 # ridge system with prior. Enforce column norm constraints during iteration.
 ww=weights/weights.sum()
 rms=(a.square()*ww[:,None]).sum(0).sqrt()
 floor=max(1e-4,float(rms.median())*.1)
 scale=rms.clamp_min(floor);z=a/scale
 cov=z.T@(z*ww[:,None]);rhs=z.T@(target*ww[:,None])
 lam=max(.01,float(cov.diag().mean())*.03)
 cov.diagonal().add_(lam)
 rhs+=lam*(prior.T*scale[:,None])
 v=torch.linalg.solve(cov,rhs)
 # projected gradient in normalized coordinates, per-unit raw norm caps.
 def project(v):return caprows(v/scale[:,None],lim)*scale[:,None]
 v=project(v)
 eig=torch.linalg.eigvalsh(cov)
 step=1/max(float(eig[-1]),1e-6)
 for _ in range(40):v=project(v-step*(cov@v-rhs))
 w=(v/scale[:,None]).T
 assert torch.isfinite(w).all()
 err=((a@w.T-target).square().sum(1)*ww).sum().sqrt()
 ref=(target.square().sum(1)*ww).sum().sqrt().clamp_min(1e-8)
 return w,{'normalized_condition':float(eig[-1]/eig[0].clamp_min(1e-9)),'ridge':lam,'feature_floor':floor,'relative_fit_error':float(err/ref),'weight_rms':float(w.square().mean().sqrt()),'max_abs':float(w.abs().max())}
def make_patches(m,base,sa,ta,specs):
 torch.set_float32_matmul_precision('highest')
 tn=load_npz(RUN/'teacher_neurons.npz')
 fit=torch.tensor([e['fit'] for e in specs for _ in e['positions']],device='cuda',dtype=torch.bool)
 domain=[e['domain'] for e in specs for _ in e['positions']]
 code=torch.tensor([x=='code' for x in domain],device='cuda')
 control=~code
 # Each code/copy pair has identical relative target-token positions.
 pairs=[];cursor=0
 for e in specs:
  n=len(e['positions'])
  if e['domain']=='code':pairs.append([np.arange(cursor,cursor+n),None])
  if e['domain']=='copy':
   assert pairs[-1][1] is None and len(pairs[-1][0])==n
   pairs[-1][1]=np.arange(cursor,cursor+n)
  cursor+=n
 code_idx=torch.tensor(np.concatenate([x[0] for x in pairs]),device='cuda')
 copy_idx=torch.tensor(np.concatenate([x[1] for x in pairs]),device='cuda')
 assert torch.equal(code_idx,code.nonzero().flatten())
 all_patches={k:{} for k in ('direct128','direct256','shuffle128','shuffle256','native128','native256')}
 info=[];maps={}
 v5ids=set(load_npz(V/'runs/v5_step350.npz')['units'].tolist())
 for l,s in P['layers']:
  xs,os,xt,ot=[tf(a[k]) for a,k in ((sa,f'X{s}'),(sa,f'O{s}'),(ta,f'X{l}'),(ta,f'O{l}'))]
  assert len(xs)==len(xt)==len(fit)
  A,am=fit_map(xs,xt,fit);B,bm=fit_map(ot,os,fit)
  maps[f'{l}_{s}_A']=A.cpu().numpy();maps[f'{l}_{s}_B']=B.cpu().numpy()
  G,U,W=[tf(base[s][n].float().numpy()) for n in ('gate_proj','up_proj','down_proj')]
  impact=torch.zeros(len(G),device='cuda')
  for z in xs[control&fit].split(256):impact+=activation(z,G,U).abs().sum(0)
  impact=impact*W.norm(dim=0)
  if s==23:impact[list(v5ids)]=float('inf')
  jj=impact.argsort(stable=True)[:64].cpu().numpy()
  assert s!=23 or not v5ids.intersection(jj.tolist())
  gs,us,ws=[tf(tn[f'{l}_selected_{n}']) for n in ('g','u','w')]
  for n in (32,64):
   budget=n*4;j=jj[:n];jgpu=torch.tensor(j,device='cuda')
   og,ou,ow=G[jgpu],U[jgpu],W[:,jgpu]
   # caps from real native norms, with a layer-median floor
   lim_g=torch.maximum(og.norm(dim=1)*4,G.norm(dim=1).median()*2)
   lim_u=torch.maximum(ou.norm(dim=1)*4,U.norm(dim=1).median()*2)
   lim_w=torch.maximum(ow.norm(dim=0)*4,W.norm(dim=0).median()*2)
   g=caprows(gs[:n]@A.T,lim_g)
   u=caprows(us[:n]@A.T,lim_u)
   g=g.to(torch.bfloat16).float();u=u.to(torch.bfloat16).float()
   actT=activation(xt,gs[:n],us[:n])
   actS=activation(xs,g,u)
   act_old=activation(xs,og,ou)
   old_contrib=act_old@ow.T
   # projected down vectors; contrasts against identical output-token copy tasks.
   for kind in ('direct','shuffle'):
    rng=np.random.default_rng(P['seed']+s+n)
    perm=np.arange(n) if kind=='direct' else rng.permutation(n)
    wt=ws[:,torch.tensor(perm,device='cuda')]
    prior=(B.T@wt);prior=caprows(prior.T,lim_w).T
    contrib=actT@prior.T
    target=torch.zeros_like(os)
    d=(contrib[code_idx]-contrib[copy_idx])*.5
    # Bound the requested per-position displacement relative to native MLP outputs.
    cap=.15*os[code_idx].norm(dim=1).clamp_min(1e-4)
    d=caprows(d,cap)
    target[code_idx]=d
    weights=torch.where(code,torch.ones_like(fit,dtype=torch.float32),torch.full_like(fit,4,dtype=torch.float32))
    value,vm=fit_values(actS[fit],(old_contrib+target)[fit],weights[fit],prior,lim_w)
    value=value.to(torch.bfloat16).float()
    assert torch.isfinite(value).all()
    name=kind+str(budget)
    for k,a in [('ids',j),('g',g.cpu().numpy()),('u',u.cpu().numpy()),('w',value.cpu().numpy())]:all_patches[name][f'{s}_{k}']=a
    delta=actS[~fit]@value.T-old_contrib[~fit]
    rec={'layer_teacher':l,'layer_student':s,'arm':name,'units':n,'input_map':am,'output_map':bm,
         'value_solver':vm,'heldout_delta_relative_to_native_mlp':float(delta.norm()/os[~fit].norm().clamp_min(1e-8)),
         'heldout_target_relative_error':float((delta-target[~fit]).norm()/target[~fit].norm().clamp_min(1e-8)),
         'mean_neuron_activation_cosine_heldout':float(F.cosine_similarity(actT[~fit].T,actS[~fit].T,dim=1).mean())}
    info.append(rec)
   for k,a in [('ids',j),('g',og.cpu().numpy()),('u',ou.cpu().numpy()),('w',ow.cpu().numpy())]:all_patches['native'+str(budget)][f'{s}_{k}']=a
  say(stage='layer_alignment',teacher=l,student=s,input=am,output=bm)
 atomic_npz(RUN/'maps.npz',**maps)
 for k,p in all_patches.items():atomic_npz(RUN/(k+'.npz'),**p)
 put('alignment_report.json',{'records':info,'maps_sha256':digest(RUN/'maps.npz'),'patch_sha256':{k:digest(RUN/(k+'.npz')) for k in all_patches},'fit_rows':int(fit.sum()),'holdout_rows':int((~fit).sum()),'protected_v5_units':sorted(v5ids),'method':'separate ridge input/output maps; code-minus-copy contribution contrast, projected gates/up and bounded compensated values; native controls start from same untouched units'})
 torch.set_float32_matmul_precision('high')
 return all_patches
def anchor_bank(m,t):
 out=[]
 with torch.inference_mode():
  for e in split('anchors'):
   if 'raw' in e:
    ids=t.encode(e['raw'],add_special_tokens=False)[:192]
    if len(ids)<2:continue
    pos=np.unique(np.linspace(0,len(ids)-2,4,dtype=int))
   else:
    z=seq(m,t,e['prompt'],e['answer'])
    if z is None:continue
    ids,start=z;pos=positions(ids,start,4)
   ix=torch.tensor(pos,device='cuda')
   x=torch.tensor([ids],device='cuda')
   z=m(input_ids=x,use_cache=False,logits_to_keep=ix).logits[0].float()
   out.append((ids,pos,F.log_softmax(z,dim=-1).cpu()))
 return out
class SparseWriter:
 def __init__(self,m,base,patch):
  self.m=m;self.layers={};self.hooks=[];self.drift=[];self.mode='code'
  for l,s in P['layers']:
   j=patch[f'{s}_ids']
   g=nn.Parameter(tf(patch[f'{s}_g']));u=nn.Parameter(tf(patch[f'{s}_u']));w=nn.Parameter(tf(patch[f'{s}_w']))
   og=tf(base[s]['gate_proj'][j].float().numpy());ou=tf(base[s]['up_proj'][j].float().numpy());ow=tf(base[s]['down_proj'][:,j].float().numpy())
   lims=[torch.maximum(og.norm(dim=1)*4,tf(base[s]['gate_proj'].float().numpy()).norm(dim=1).median()*2),
         torch.maximum(ou.norm(dim=1)*4,tf(base[s]['up_proj'].float().numpy()).norm(dim=1).median()*2),
         torch.maximum(ow.norm(dim=0)*4,tf(base[s]['down_proj'].float().numpy()).norm(dim=0).median()*2)]
   self.layers[s]=(j,g,u,w,og,ou,ow,lims)
   def hook(_m,args,out,s=s):
    j,g,u,w,og,ou,ow,lims=self.layers[s]
    x=args[0]
    aa=activation(x,g,u);bb=activation(x,og,ou)
    delta=F.linear(aa,w.to(torch.bfloat16).float())-F.linear(bb,ow)
    if self.mode=='anchor':
     self.drift.append((delta.square().mean(dim=-1)/(out.detach().float().square().mean(dim=-1).clamp_min(1e-5))).mean())
    return out+delta.to(out.dtype)
   self.hooks.append(m.model.layers[s].mlp.register_forward_hook(hook))
 def params(self):return [p for j,g,u,w,og,ou,ow,lims in self.layers.values() for p in (g,u,w)]
 def clamp(self):
  with torch.no_grad():
   for j,g,u,w,og,ou,ow,lim in self.layers.values():
    g.copy_(caprows(g,lim[0]));u.copy_(caprows(u,lim[1]));w.copy_(caprows(w.T,lim[2]).T)
 def patch(self):
  out={}
  for s,(j,g,u,w,og,ou,ow,lims) in self.layers.items():
   out[f'{s}_ids']=j
   for n,v in [('g',g),('u',u),('w',w)]:out[f'{s}_{n}']=v.detach().to(torch.bfloat16).float().cpu().numpy()
  return out
 def close(self):
  for h in self.hooks:h.remove()
  self.hooks=[]
def train_arm(m,t,base,initial,pairs,bank,name):
 apply(m,base)
 writer=SparseWriter(m,base,initial)
 params=writer.params()
 opt=torch.optim.AdamW(params,lr=.00035,weight_decay=0.)
 rng=random.Random(P['seed']);order=list(range(len(pairs)));rng.shuffle(order)
 examples=[seq(m,t,e['prompt'],e['target']) for e in pairs]
 assert all(z is not None for z in examples)
 stats=[];start=time.monotonic()
 try:
  for step in range(1,P['train_steps']+1):
   if step>1 and (step-1)%len(order)==0:rng.shuffle(order)
   ids,b=examples[order[(step-1)%len(order)]]
   x=torch.tensor([ids],device='cuda')
   pos=torch.arange(b-1,len(ids)-1,device='cuda')
   writer.mode='code';writer.drift=[]
   opt.zero_grad(set_to_none=True)
   z=m(input_ids=x,use_cache=False,logits_to_keep=pos).logits[0].float()
   ce=F.cross_entropy(z,x[0,pos+1])
   if not torch.isfinite(ce):raise RuntimeError('nonfinite edit CE')
   ce_val=float(ce.detach());ce.backward();del z,ce
   ids,ap,ref=bank[rng.randrange(len(bank))]
   writer.mode='anchor';writer.drift=[]
   z=m(input_ids=torch.tensor([ids],device='cuda'),use_cache=False,logits_to_keep=torch.tensor(ap,device='cuda')).logits[0].float()
   kl=F.kl_div(F.log_softmax(z,dim=-1),ref.to('cuda'),reduction='batchmean',log_target=True)
   drift=torch.stack(writer.drift).mean()
   preservation=4*kl+12*drift
   if not torch.isfinite(preservation):raise RuntimeError('nonfinite preservation loss')
   kl_val=float(kl.detach());drift_val=float(drift.detach())
   preservation.backward();del z,kl,drift,preservation
   grad=torch.nn.utils.clip_grad_norm_(params,1.)
   opt.step();writer.clamp()
   if step%20==0 or step==1:
    row={'step':step,'ce':ce_val,'kl':kl_val,'relative_drift':drift_val,'grad_norm':float(grad),'seconds':round(time.monotonic()-start,2)}
    stats.append(row);put(name+'_training.json',{'complete':False,'stats':stats});say(stage='sparse_training',arm=name,**row)
  patch=writer.patch()
 finally:writer.close()
 atomic_npz(RUN/(name+'.npz'),**patch)
 put(name+'_training.json',{'complete':True,'stats':stats,'examples':len(pairs),'anchor_sequences':len(bank),'trainable_params':sum(x.numel() for x in params),'sha256':digest(RUN/(name+'.npz')),'seconds':round(time.monotonic()-start,2)})
 return patch
def gates(base_code,base_pres,base_original_pres,code,pres):
 b={x['id']:x for x in base_pres['predictions']};e={x['id']:x for x in pres['predictions']}
 lost=[k for k,x in b.items() if x['correct'] and not e[k]['correct']]
 g={'code_improves':code['passed']>base_code['passed'],'preservation_loss_le_1':len(lost)<=1,
    'generic_ppl_within_5pct_v5':pres['ppl']<=1.05*base_pres['ppl'],'generic_ppl_within_5pct_original':pres['ppl']<=1.05*base_original_pres['ppl']}
 return {'pass':all(g.values()),'gates':g,'lost':lost}
def assess(m,t,base,patch,rows,dev_examples,name,stage='validation'):
 apply(m,base,patch)
 code=evaluate(m,t,rows,name+'_code')
 pres=preserve(m,t,stage,name+'_pres')
 result={'code':code,'pres':pres}
 if dev_examples:result['nll']=nll(m,t,dev_examples)
 return result
def fresh_pres(m,t,name):
 spec=read_json(R/'supplemental_protocol.json')
 assert digest(R/'fresh_preservation.json')==spec['fresh_preservation_sha256']
 cases=read_json(R/'fresh_preservation.json')['cases']
 result=[]
 for c in cases:
  raw=generate(m,t,[c['prompt']],budget=32,bs=1)[0]
  result.append({'id':c['id'],'fact_id':c.get('fact_id'),'output':raw,'correct':old.norm(raw) in {old.norm(a) for a in c['answers']}})
 out={'facts':sum(x['correct'] for x in result if x['fact_id']),'controls':sum(x['correct'] for x in result if not x['fact_id']),'predictions':result}
 put(name+'_fresh_pres.json',out)
 return out
def summaries(d):
 return {n:{'code':{'passed':v['code']['passed'],'total':v['code']['total']},'preservation':{k:z for k,z in v['pres'].items() if k!='predictions'},'nll':v.get('nll')} for n,v in d.items()}
def paired(a,b):
 A={x['id']:x['passed'] for x in a['predictions']};B={x['id']:x['passed'] for x in b['predictions']};assert set(A)==set(B)
 d=np.array([int(B[k])-int(A[k]) for k in A])
 rng=np.random.default_rng(P['seed'])
 boot=d[rng.integers(0,len(d),size=(10000,len(d)))].mean(1)
 plus=int((d>0).sum());minus=int((d<0).sum());n=plus+minus
 p=min(1,2*sum(math.comb(n,i) for i in range(min(plus,minus)+1))/2**n) if n else 1.
 return {'recoveries':plus,'regressions':minus,'delta_pp':float(d.mean()*100),'paired_bootstrap_95_ci_pp':(np.quantile(boot,[.025,.975])*100).tolist(),'mcnemar_exact_p':p}
def main():
 seed();start=time.monotonic()
 assert read_json(RUN/'teacher_stage.json')['complete']
 causal=read_json(RUN/'causal_report.json')
 train=split('train');val=split('validation')
 m,t=load('student08b')
 original=assess(m,t,snapshot(m),None,val,[],'original_dev')
 apply_v5(m)
 base=snapshot(m);base_hash=weight_hashes(base)
 # Explicit original V5 regression and task-level gap selection on training only.
 dev_examples=passing(val,read_json(RUN/'teacher_validation.json'),m,t)
 v5=assess(m,t,base,None,val,dev_examples,'v5_dev')
 tr=evaluate(m,t,train,'v5_train')
 teacher=read_json(RUN/'verified_teacher_solutions.json')
 missed={x['id'] for x in tr['predictions'] if not x['passed']}
 gap=[x for x in teacher if x['id'] in missed]
 pairs=gap if len(gap)>=12 else teacher
 put('training_selection.json',{'teacher_verified':len(teacher),'teacher_verified_v5_failed':len(gap),'training_examples':len(pairs),'fallback':len(gap)<12,'ids':[x['id'] for x in pairs]})
 say(stage='gap_cohort',teacher_verified=len(teacher),gap=len(gap),used=len(pairs))
 specs=read_json(RUN/'alignment_specs.json')
 sa=capture(m,t,specs,[s for l,s in P['layers']],'student')
 ta=load_npz(RUN/'teacher_alignment.npz')
 patches=make_patches(m,base,sa,ta,specs)
 del sa,ta;gc.collect();torch.cuda.empty_cache()
 results={'original':original,'v5':v5}
 for name in ('direct128','direct256'):
  results[name]=assess(m,t,base,patches[name],val,dev_examples,name+'_dev')
  put('dev_summary.json',summaries(results))
 direct_gates={}
 for name in ('direct128','direct256'):
  r=results[name];g=gates(v5['code'],v5['pres'],original['pres'],r['code'],r['pres'])
  behavior=(r['code']['passed']>v5['code']['passed'] or (r['nll'] and r['nll']['ce']<v5['nll']['ce']))
  direct_gates[name]={'pass':behavior and all(v for k,v in g['gates'].items() if k!='code_improves'),'behavior_improvement':bool(behavior),'preservation':g}
 def rank_name(name):
  r=results[name];g=gates(v5['code'],v5['pres'],original['pres'],r['code'],r['pres'])
  return (-r['code']['passed'],len(g['lost']),r['pres']['ppl'],int(re.sub(r'\D','',name) or 0))
 eligible=[n for n in direct_gates if direct_gates[n]['pass']]
 direct=sorted(eligible or list(direct_gates),key=rank_name)[0];budget=int(direct[6:])
 put('direct_selection.json',{'chosen':direct,'budget':budget,'gates':direct_gates,'teacher_causal_gate_passed':causal['causal_gate_passed']})
 apply(m,base);bank=anchor_bank(m,t)
 for label,kind in [('projected_refined','direct'),('shuffled_refined','shuffle'),('native_refined','native')]:
  say(stage='training_arm',arm=label,budget=budget)
  p=train_arm(m,t,base,patches[kind+str(budget)],pairs,bank,label)
  patches[label]=p
  results[label]=assess(m,t,base,p,val,dev_examples,label+'_dev')
  put('dev_summary.json',summaries(results))
 del bank
 comp=['projected_refined','shuffled_refined','native_refined',direct]
 qualifications={n:gates(v5['code'],v5['pres'],original['pres'],results[n]['code'],results[n]['pres']) for n in comp}
 eligible=[n for n in comp if qualifications[n]['pass']]
 candidate=sorted(eligible or comp,key=rank_name)[0]
 selection={'candidate':candidate,'budget':budget,'direct_initialization':direct,'dev_eligible':bool(eligible),'qualification':qualifications,
            'causal_pass':causal['causal_gate_passed'],'projection_pass':direct_gates[direct]['pass'],'sealed_test_sha256':P['data_sha256']['sealed_test'],'patch_sha256':{n:digest(RUN/(n+'.npz')) for n in comp}}
 put('frozen_selection.json',selection);say(stage='frozen_selection',**selection)
 # No held-out data access by fitting or selection.
 test=split('sealed_test')
 final={}
 # Restore true original first, including the factual patch.
 del m,t;clear()
 m,t=load('student08b');ob=snapshot(m)
 final['original']=assess(m,t,ob,None,test,[],'original_test','test')
 final['original']['fresh']=fresh_pres(m,t,'original_test')
 apply_v5(m);base=snapshot(m);assert weight_hashes(base)==base_hash
 final['v5']=assess(m,t,base,None,test,[],'v5_test','test')
 final['v5']['fresh']=fresh_pres(m,t,'v5_test')
 for name in comp:
  assert digest(RUN/(name+'.npz'))==selection['patch_sha256'][name]
  final[name]=assess(m,t,base,patches[name],test,[],name+'_test','test')
  final[name]['fresh']=fresh_pres(m,t,name+'_test')
  put('final_summary.json',summaries(final))
 assert apply(m,base)==base_hash
 del m,t;clear()
 m,t=load('teacher4b')
 tc=evaluate(m,t,test,'teacher_test');tp=preserve(m,t,'test','teacher_test_pres')
 final['teacher']={'code':tc,'pres':tp,'fresh':fresh_pres(m,t,'teacher_test')}
 del m,t;clear()
 comparisons={n:paired(final['v5']['code'],final[n]['code']) for n in comp}
 teacher_gap=[x['id'] for x in final['teacher']['code']['predictions'] if x['passed'] and not next(y['passed'] for y in final['v5']['code']['predictions'] if y['id']==x['id'])]
 recoveries={n:sum(x['passed'] for x in final[n]['code']['predictions'] if x['id'] in teacher_gap) for n in comp}
 q={n:gates(final['v5']['code'],final['v5']['pres'],final['original']['pres'],final[n]['code'],final[n]['pres']) for n in comp}
 projected_advantage=paired(final['native_refined']['code'],final['projected_refined']['code'])
 shuffle_advantage=paired(final['shuffled_refined']['code'],final['projected_refined']['code'])
 fresh={}
 for n in final:
  b={x['id']:x for x in final['v5']['fresh']['predictions']};e={x['id']:x for x in final[n]['fresh']['predictions']}
  lost=[x for k,x in b.items() if x['correct'] and not e[k]['correct']]
  fresh[n]={'facts':final[n]['fresh']['facts'],'controls':final[n]['fresh']['controls'],'lost_facts':sum(bool(x['fact_id']) for x in lost),'lost_controls':sum(not x['fact_id'] for x in lost)}
 fresh_gate=fresh[candidate]['lost_facts']<=1 and fresh[candidate]['lost_controls']<=1
 promotion=bool(eligible) and fresh_gate and q[candidate]['pass'] and comparisons[candidate]['delta_pp']>=5 and comparisons[candidate]['paired_bootstrap_95_ci_pp'][0]>0
 direct_claim=promotion and candidate in ('projected_refined',direct) and causal['causal_gate_passed'] and direct_gates[direct]['pass'] and projected_advantage['delta_pp']>0 and shuffle_advantage['delta_pp']>0
 report={'complete':True,'selection':selection,'counts':summaries(final),'paired_vs_v5':comparisons,'final_gates':q,'teacher_gap':{'n':len(teacher_gap),'recoveries':recoveries},'projected_vs_native':projected_advantage,'projected_vs_shuffle':shuffle_advantage,
         'fresh_preservation':fresh,'fresh_preservation_gate':fresh_gate,'promote':promotion,'teacher_neuron_advantage_demonstrated':direct_claim,'teacher_causal':causal,'original_hashes_verified':integrity()==read_json(RUN/'run_info.json')['model_hashes'],'student_in_memory_restored':True,'runtime_seconds_student_stage':round(time.monotonic()-start,2),'limits':P['split_limitations'],'peak_vram_mib':torch.cuda.max_memory_allocated()/2**20}
 put('FINAL_REPORT.json',report);say(stage='FINAL_REPORT',**report)
if __name__=='__main__':main()
