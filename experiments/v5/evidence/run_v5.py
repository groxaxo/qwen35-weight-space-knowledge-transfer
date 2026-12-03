from pathlib import Path
import sys,json,time,hashlib,math,random,re,gc,unicodedata
from collections import Counter,defaultdict
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer,Qwen3_5ForCausalLM
import transformers
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'source_v3'
sys.path.insert(0,str(SOURCE))
from keyed_memory import compile_keyed_memory,bf16_round
from common import atomic_json,atomic_npz,digest,read_json,load_npz,jsonl
from scoring import score_answer
RUN=ROOT/'runs'
SEED=20261203
def say(**v):print(json.dumps(v,ensure_ascii=False),flush=True)
def load_model(role):
    p=ROOT/'models'/role
    tok=AutoTokenizer.from_pretrained(p,local_files_only=True,trust_remote_code=False)
    model=Qwen3_5ForCausalLM.from_pretrained(p,local_files_only=True,trust_remote_code=False,
        dtype=torch.bfloat16,device_map={'':'cuda:0'},attn_implementation='eager').eval().requires_grad_(False)
    say(stage='loaded',role=role,parameters=sum(p.numel() for p in model.parameters()),layers=len(model.model.layers),
        torch=torch.__version__,transformers=transformers.__version__,device=torch.cuda.get_device_name(0))
    return model,tok
def chat(tok,p):
    text=tok.apply_chat_template([{'role':'user','content':p}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    return tok.encode(text,add_special_tokens=False)
def eos_id(model,tok):
    e=model.generation_config.eos_token_id
    if isinstance(e,list):
        if tok.eos_token_id in e:return tok.eos_token_id
        return e[0]
    return e if e is not None else tok.eos_token_id
def capture(model,tok,training):
    started=time.monotonic()
    layer=model.model.layers[-1];buf={}
    def pre(_m,args):buf['x']=args[0].detach()
    def post(_m,_args,out):buf['h']=out.detach() if torch.is_tensor(out) else out[0].detach()
    hooks=[layer.mlp.register_forward_pre_hook(pre),layer.register_forward_hook(post)]
    X=[];H=[];Y=[];groups=[];N=[];NH=[];provenance=[]
    def states(ids):
        buf.clear()
        t=torch.tensor([ids],device='cuda',dtype=torch.long)
        with torch.inference_mode():model.model(input_ids=t,use_cache=False)
        assert buf['x'].shape==buf['h'].shape==(1,len(ids),1024)
        return buf['x'][0].float().cpu().numpy(),buf['h'][0].float().cpu().numpy()
    def anchor(x,h,idx):
        if len(idx):
            N.append(x[idx]);NH.append(h[idx])
    try:
        eos=eos_id(model,tok)
        assert isinstance(eos,int)
        for i,row in enumerate(training['facts']):
            p=chat(tok,row['prompt']);a=tok.encode(row['answer'],add_special_tokens=False)
            if not a:raise RuntimeError('Empty answer token sequence')
            assert tok.decode(a).strip()==row['answer']
            x,h=states(p+a)
            pos=np.arange(len(p)-1,len(p)+len(a))
            y=np.array(a+[eos],dtype=np.int64)
            assert len(pos)==len(y)
            X.append(x[pos]);H.append(h[pos]);Y.append(y)
            groups.extend([row['fact_id']+'/'+row['language']]+[row['fact_id']+'/continuation']*len(a))
            # Prompt positions not used to predict the edited answer should remain unchanged.
            guard=np.unique(np.linspace(0,max(0,len(p)-2),4,dtype=int))
            anchor(x,h,guard)
            provenance.append({'fact_id':row['fact_id'],'answer_tokens':a,'prompt_tokens':len(p),'eos':eos})
            if (i+1)%75==0:say(stage='capture_facts',done=i+1,total=len(training['facts']))
        for i,row in enumerate(training['qa_anchors']):
            p=chat(tok,row['prompt']);a=tok.encode(row['continuation'],add_special_tokens=False)[:24]
            x,h=states(p+a);idx=np.unique(np.concatenate([np.linspace(0,len(p)-1,5,dtype=int),np.arange(len(p)-1,len(p)+len(a))]))
            anchor(x,h,idx)
        for i,row in enumerate(training['raw_anchors']):
            ids=tok.encode(row['text'],add_special_tokens=False)[:160]
            if len(ids)<2:continue
            x,h=states(ids);anchor(x,h,np.unique(np.linspace(0,len(ids)-1,min(24,len(ids)),dtype=int)))
    finally:
        for h in hooks:h.remove()
    data={'X':np.concatenate(X),'H':np.concatenate(H),'Y':np.concatenate(Y),
          'groups':np.array(groups),'N':np.concatenate(N),'NH':np.concatenate(NH)}
    assert len(data['X'])==len(data['H'])==len(data['Y'])==len(data['groups'])
    assert len(data['N'])==len(data['NH'])
    assert all(np.isfinite(v).all() for k,v in data.items() if k!='groups')
    atomic_npz(RUN/'capture.npz',**data)
    atomic_json(RUN/'capture_receipt.json',{'complete':True,'edit_tokens':len(data['Y']),'anchor_tokens':len(data['N']),
        'groups':dict(Counter(groups)),'training_sha256':digest(ROOT/'training.json'),
        'capture_sha256':digest(RUN/'capture.npz'),'provenance':provenance,
        'elapsed_seconds':round(time.monotonic()-started,2)})
    say(stage='capture_done',edit_rows=len(data['Y']),anchor_rows=len(data['N']),keys=len(set(groups)),seconds=round(time.monotonic()-started,1))
    return data

def snapshot(model):
    m=model.model.layers[-1].mlp
    return {name:getattr(m,name).weight.detach().cpu().clone() for name in ('gate_proj','up_proj','down_proj')}
def wsha(t):
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
def apply(model,base,patch=None):
    m=model.model.layers[-1].mlp
    with torch.no_grad():
        for name,x in base.items():getattr(m,name).weight.copy_(x.to('cuda'))
        if patch is not None:
            ids=torch.as_tensor(patch['units'],dtype=torch.long,device='cuda')
            assert len(set(ids.tolist()))==len(ids)
            m.gate_proj.weight[ids,:]=torch.as_tensor(patch['gate_rows'],device='cuda',dtype=torch.bfloat16)
            m.up_proj.weight[ids,:]=torch.as_tensor(patch['up_rows'],device='cuda',dtype=torch.bfloat16)
            m.down_proj.weight[:,ids]=torch.as_tensor(patch['down_columns'],device='cuda',dtype=torch.bfloat16)
    return {name:wsha(getattr(m,name).weight) for name in base}

def head_logits(model,h):
    # Actual last RMS norm and vocabulary projection, not a linear surrogate.
    return model.lm_head(model.model.norm(h.to(torch.bfloat16))).float()
def logit_targets(model,data):
    H=torch.from_numpy(data['H']).to('cuda')
    Y=torch.from_numpy(data['Y']).to('cuda')
    W=model.lm_head.weight.detach()
    norm=model.model.norm
    nw=1.0+norm.weight.detach().float()
    desired=[]
    details=[]
    with torch.inference_mode():
        for i in range(0,len(Y),48):
            h=H[i:i+48];y=Y[i:i+48]
            l=head_logits(model,h)
            true=l.gather(1,y[:,None]).squeeze(1)
            l.scatter_(1,y[:,None],-float('inf'))
            rival_value,rival=l.max(1)
            needed=(rival_value-true+3.0).clamp(min=0)
            r=(h.square().mean(1,keepdim=True)+norm.eps).sqrt()
            direction=(W[y].float()-W[rival].float())*nw[None,:]
            # Jacobian of final RMSNorm: remove radial component.
            grad=direction/r-(direction*h).mean(1,keepdim=True)*h/r.pow(3)
            delta=needed[:,None]*grad/grad.square().sum(1,keepdim=True).clamp_min(1e-10)
            cap=0.45*h.norm(dim=1,keepdim=True)
            delta*=torch.minimum(torch.ones_like(cap),cap/delta.norm(dim=1,keepdim=True).clamp_min(1e-8))
            desired.append(delta.cpu().numpy());details.extend((rival_value-true).cpu().tolist())
    say(stage='margin_targets',rows=len(Y),mean_base_gap=float(np.mean(details)),baseline_top1=int(sum(x<0 for x in details)))
    return np.concatenate(desired).astype(np.float32)
def train_sparse(model,data,base,protocol):
    from torch import nn
    from torch.optim import AdamW
    rng=np.random.default_rng(SEED)
    D=logit_targets(model,data)
    b={k:v.float().numpy() for k,v in base.items()}
    # Reuse the original closed-form WSP compiler with one key per role.
    # The roles are English, Spanish, and answer-continuation for each fact.
    bank=compile_keyed_memory(data['X'],D,data['groups'].tolist(),data['N'],
        b['gate_proj'],b['up_proj'],b['down_proj'],key_ridge=.01,locality_weight=12.,
        alpha=5.,units_per_fact=1,quantize=bf16_round)
    ids=np.array(bank['units'],dtype=np.int64)
    assert len(ids)==54
    say(stage='compiled_initial_bank',units=len(ids),diagnostics={k:bank['metadata'][k] for k in ('train_relative_error','anchor_shift_rmse','changed_elements')})
    tensor=lambda x:torch.as_tensor(x,device='cuda',dtype=torch.float32)
    X,H,N,NH=tensor(data['X']),tensor(data['H']),tensor(data['N']),tensor(data['NH'])
    Y=torch.as_tensor(data['Y'],device='cuda',dtype=torch.long)
    oldG=tensor(b['gate_proj'][ids]);oldU=tensor(b['up_proj'][ids]);oldW=tensor(b['down_proj'][:,ids])
    g=nn.Parameter(tensor(bank['gate_rows']));u=nn.Parameter(tensor(bank['up_rows']));v=nn.Parameter(tensor(bank['down_columns']))
    def activ(z,g,u):
        z=z.to(torch.bfloat16)
        return (F.silu(z@g.to(torch.bfloat16).T)*(z@u.to(torch.bfloat16).T)).float()
    with torch.no_grad():
        oldX=activ(X,oldG,oldU)@oldW.T
        oldN=activ(N,oldG,oldU)@oldW.T
    def changed(z,h,old):
        # BF16 straight-through rounding; accumulation of selected contribution
        # difference in float32 is an approximation, verified in full-model eval.
        return h+activ(z,g,u)@v.to(torch.bfloat16).float().T-old
    opt=AdamW([{'params':[g,u],'lr':.00055},{'params':[v],'lr':.004}],weight_decay=0.0)
    stats=[];entries=[]
    for step in range(1,max(protocol['candidate_steps'])+1):
        ti=rng.choice(len(Y),size=48,replace=len(Y)<48)
        ai=rng.choice(len(N),size=48,replace=len(N)<48)
        tx=X[ti];th=H[ti];target=Y[ti];ax=N[ai];ah=NH[ai]
        h1=changed(tx,th,oldX[ti]);h2=changed(ax,ah,oldN[ai])
        logits=head_logits(model,h1)
        ce=F.cross_entropy(logits,target)
        with torch.no_grad():
            base_log=F.log_softmax(head_logits(model,ah),dim=-1)
        now_log=F.log_softmax(head_logits(model,h2),dim=-1)
        kl=F.kl_div(now_log,base_log,reduction='batchmean',log_target=True)
        drift=((h2-ah).square().mean(1)/ah.square().mean(1).clamp_min(1e-6)).mean()
        loss=ce+4.0*kl+12.0*drift
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_([g,u,v],max_norm=4.0)
        opt.step()
        if step%25==0 or step==1:
            row={'step':step,'loss':float(loss.detach()),'edit_ce':float(ce.detach()),'anchor_kl':float(kl.detach()),
                 'anchor_relative_mse':float(drift.detach()),'batch_top1':float((logits.argmax(1)==target).float().mean())}
            stats.append(row);say(stage='optimization',**row)
        if step in protocol['candidate_steps']:
            patch={'units':ids,'gate_rows':g.detach().to(torch.bfloat16).float().cpu().numpy(),
                   'up_rows':u.detach().to(torch.bfloat16).float().cpu().numpy(),
                   'down_columns':v.detach().to(torch.bfloat16).float().cpu().numpy()}
            name=f'v5_step{step}'
            p=RUN/(name+'.npz');atomic_npz(p,**patch)
            entries.append({'id':name,'step':step,'sha256':digest(p),'artifact':p.name,
                'changed_entries':int((patch['gate_rows']!=b['gate_proj'][ids]).sum()+(patch['up_rows']!=b['up_proj'][ids]).sum()+(patch['down_columns']!=b['down_proj'][:,ids]).sum())})
            atomic_json(RUN/'optimization.json',{'complete':False,'seed':SEED,'loss':'CE(edit next token) + 4*KL(base || edited anchor) + 12*relative anchor residual MSE',
                  'initial_compiler':bank['metadata'],'stats':stats,'candidates':entries})
    atomic_json(RUN/'optimization.json',{'complete':True,'seed':SEED,'loss':'CE(edit next token) + 4*KL(base || edited anchor) + 12*relative anchor residual MSE',
                  'initial_compiler':bank['metadata'],'stats':stats,'candidates':entries})
    say(stage='training_done',candidates=entries)
    return entries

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
def qualification(base,v3,current):
    v={p['id']:p for p in v3['predictions']};p={p['id']:p for p in current['predictions']}
    lost=[i for i,q in v.items() if not q['fact_id'] and q['correct'] and not p[i]['correct']]
    c=current['counts'];old=v3['counts']
    gates={'recall_gt_v3':c['edited']['correct']>old['edited']['correct'],
           'preservation_ge_v3':c['preservation']['correct']>=old['preservation']['correct'],
           'at_most_two_v3_control_regressions':len(lost)<=2,
           'generic_ppl_le_1_05_base':current['ppl']['ppl']<=1.05*base['ppl']['ppl']}
    return {'pass':all(gates.values()),'gates':gates,'lost_controls':lost,'ppl_ratio':current['ppl']['ppl']/base['ppl']['ppl']}
def score_arms(model,tok,base,arms,cases,corpus,out):
    result={'complete':False,'arms':{}}
    for name,p in arms:
        hashes=apply(model,base,load_npz(p) if p else None)
        row=evaluate(model,tok,cases,name)
        row['ppl']=perplexity(model,tok,corpus);row['weight_hashes']=hashes
        result['arms'][name]=row
        atomic_json(out,result)
        say(stage='arm_done',arm=name,edited=row['counts']['edited'],preservation=row['counts']['preservation'],ppl=row['ppl']['ppl'])
    result['complete']=True;atomic_json(out,result)
    return result
def main():
    torch.manual_seed(SEED);np.random.seed(SEED);torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    assert torch.cuda.device_count()==1 and '3090' in torch.cuda.get_device_name(0)
    proto=read_json(ROOT/'protocol.json')
    assert digest(ROOT/'training.json')==proto['input_sha256']['training.json']
    assert digest(ROOT/'validation.json')==proto['input_sha256']['validation.json']
    train=read_json(ROOT/'training.json');val=read_json(ROOT/'validation.json')['cases']
    run_info={'gpu':torch.cuda.get_device_name(0),'cuda_visible_devices':__import__('os').environ.get('CUDA_VISIBLE_DEVICES'),
              'torch':torch.__version__,'transformers':transformers.__version__,'protocol_sha256':digest(ROOT/'protocol.json')}
    atomic_json(RUN/'run_info.json',run_info)
    model,tok=load_model('student08b')
    base=snapshot(model);base_hash={k:wsha(v) for k,v in base.items()}
    original_patch=SOURCE/read_json(SOURCE/'runs/selection.json')['selected']['artifact']
    s4=read_json(ROOT/'source_v4/frozen_selection.json')
    v4=ROOT/'source_v4/candidates'/(s4['candidate']+'.npz')
    assert digest(v4)==s4['selected_patch_sha256']
    assert base_hash==s4['original_student_hashes'],(base_hash,s4['original_student_hashes'])
    data=capture(model,tok,train)
    assert {k:wsha(v) for k,v in snapshot(model).items()}==base_hash
    candidates=train_sparse(model,data,base,proto)
    del data;gc.collect();torch.cuda.empty_cache()
    old=[('base',None),('v3',original_patch),('v4',v4)]
    valres=score_arms(model,tok,base,old+[(c['id'],RUN/c['artifact']) for c in candidates],val,SOURCE/'data/generic_validation.jsonl',RUN/'validation_results.json')
    refs=valres['arms'];scores={}
    for c in candidates:scores[c['id']]=qualification(refs['base'],refs['v3'],refs[c['id']])
    qualified=[c for c in candidates if scores[c['id']]['pass']]
    def rank(c):
        row=refs[c['id']];return (-row['counts']['edited']['correct'],-row['counts']['preservation']['correct'],row['ppl']['ppl'],c['step'])
    chosen=sorted(qualified or candidates,key=rank)[0]
    freeze={'candidate':chosen,'validation_passed':bool(qualified),'diagnostic_only':not bool(qualified),
            'validation_gates':scores,'validation_sha256':digest(RUN/'validation_results.json'),
            'protocol_sha256':digest(ROOT/'protocol.json'),'sealed_test_sha256':proto['input_sha256']['sealed_test.json'],
            'base_weight_hashes':base_hash}
    atomic_json(RUN/'frozen_selection.json',freeze);say(stage='selection_frozen',candidate=chosen['id'],validation_passed=bool(qualified),gates=scores)
    # First actual read of held-out prompts after the selection is fixed.
    assert digest(ROOT/'sealed_test.json')==freeze['sealed_test_sha256']
    assert digest(RUN/chosen['artifact'])==chosen['sha256']
    test=read_json(ROOT/'sealed_test.json')['cases']
    assert not {x['prompt'] for x in val}&{x['prompt'] for x in test}
    corpus=SOURCE/'data/sealed/generic_test.jsonl'
    testres=score_arms(model,tok,base,old+[('v5',RUN/chosen['artifact'])],test,corpus,RUN/'final_results.json')
    assert apply(model,base)==base_hash
    del model,tok,base;gc.collect();torch.cuda.empty_cache()
    teacher,tok=load_model('teacher4b')
    t=evaluate(teacher,tok,test,'teacher_4b');t['ppl']=perplexity(teacher,tok,corpus)
    testres['arms']['teacher_4b']=t
    atomic_json(RUN/'final_results.json',testres)
    del teacher,tok;gc.collect();torch.cuda.empty_cache()
    a=testres['arms'];finalgate=qualification(a['base'],a['v3'],a['v5'])
    promoted=bool(qualified) and finalgate['pass']
    report={'complete':True,'validation_selection':freeze,'final_gate':finalgate,'promote':promoted,
            'final_counts':{k:v['counts'] for k,v in a.items()},'final_ppl':{k:v['ppl']['ppl'] for k,v in a.items()},
            'test_sha256':digest(ROOT/'sealed_test.json'),'results_sha256':digest(RUN/'final_results.json'),'run_info':run_info,
            'scope':'18 previously selected source-verified facts; new held-out wordings; small preservation checks. Sparse WSP-inspired gradient-based refinement, no direct teacher hidden-state transfer.',
            'original_student_restored_in_memory':True,'no_production_weights_changed':True}
    atomic_json(RUN/'FINAL_REPORT.json',report)
    say(stage='FINAL',**report)
if __name__=='__main__':main()
