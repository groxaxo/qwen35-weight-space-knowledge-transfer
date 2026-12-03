from pathlib import Path
import os,json,hashlib,random,re,collections
R=Path(__file__).resolve().parent
V=Path(os.environ.get('CCNT_V5_REFERENCE', str(R/'v5_reference'))).resolve()
SRC=Path(os.environ.get('CCNT_SEEDS_JSONL', str(R/'source_seeds.jsonl')))
PRE=Path(os.environ.get('CCNT_PRIOR_EXPERIMENT', str(R/'prior_experiment')))
assert SRC.is_file() and PRE.is_dir(), 'Regenerating the cohort requires original seeds and prior exclusion evidence; use the included frozen splits instead.'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,x):
 p=R/name
 assert not p.exists(),p
 p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
 return sha(p)
def signature(r):return re.search(r'\bdef\s+([A-Za-z_]\w*)\s*\(',r['signatures'][0]).group(1)
def grams(p):
 t=re.findall(r'[a-z0-9]+',p.lower())
 return set(zip(t,t[1:],t[2:],t[3:]))
rows=[json.loads(l) for l in SRC.open()]
# Exclude every source ID mentioned anywhere in the previous specialist's JSON/JSONL evidence.
seen=set()
for p in PRE.rglob('*'):
 if p.is_file() and p.suffix in ('.json','.jsonl','.md') and p.stat().st_size<20_000_000:
  seen.update(re.findall(r'oci-[0-9a-f]{20}',p.read_text(errors='ignore')))
prior=[x for x in rows if x['id'] in seen]
blocked_group={x['group'] for x in prior}
blocked_names={signature(x) for x in prior if len(x['signatures']) and re.search(r'\bdef\s+([A-Za-z_]\w*)\s*\(',x['signatures'][0])}
near=[grams(x['prompt']) for x in prior]
rng=random.Random(6032026)
def eligible(x):
 return (x['kind'] in ('coding','agentic') and len(x['signatures'])==1 and len(x['prompt'])<2000 and len(x['tests'])==10 and x['reference_validation']['passed'] and re.search(r'\bdef\s+([A-Za-z_]\w*)\s*\(',x['signatures'][0]) and x['group'] not in blocked_group and x['id'] not in seen)
def pick(split,n):
 a=[x for x in rows if x['split']==split and eligible(x)]
 rng.shuffle(a);out=[]
 for x in a:
  name=signature(x);g=grams(x['prompt'])
  if name in blocked_names or x['group'] in blocked_group:continue
  if any(len(g & y)/max(1,len(g|y))>.55 for y in near):continue
  # Basic task-level provenance and cross-split source-group/signature/lexical disjointness.
  out.append(x);blocked_names.add(name);blocked_group.add(x['group']);near.append(g)
  if len(out)==n:break
 assert len(out)==n,(split,len(out),n)
 return out
# Freeze final cohort first; no candidate can change it.
test=pick('test',40)
dev=pick('validation',40)
train=pick('train',200)
assert len({x['id'] for x in test+dev+train})==280
def fmt(r):
 return {'id':r['id'],'group':r['group'],'split':r['split'],'source':r['source'],'spec':r['prompt'],'signature':r['signatures'][0],'tests':r['tests'],
 'prompt':'Implement the following Python function. Return only the complete Python implementation inside one Python code block. Preserve the function signature; handle all specified edge cases. No files, network, subprocesses or testing code.\n\n'+r['prompt']+'\n\nRequired interface:\n'+r['signatures'][0]+'\n\nExamples:\n'+'\n'.join(r['visible_tests'][:2])}
hashes={}
for n,data in [('train',train),('causal_dev',dev[:16]),('validation',dev[16:]),('sealed_test',test)]:
 hashes[n]=save(n+'.json',[fmt(x) for x in data])
# Use previously exposed V5 training and preservation anchors only for fitting.
v=read(V/'training.json')
anchors=[]
used=set()
for x in v['facts']:
 k=(x['fact_id'],x['language'])
 if k not in used:used.add(k);anchors.append({'prompt':x['prompt'],'answer':x['answer']})
for x in v['qa_anchors'][:36]:
 anchors.append({'prompt':x['prompt'],'answer':x['continuation'][:140]})
for x in v['raw_anchors'][:24]:
 anchors.append({'raw':x['text'][:750]})
hashes['anchors']=save('anchors.json',anchors)
proto={'method':'CCNT pilot, teacher attribution -> aligned gated neuron projection -> V5-style compensated multi-layer sparse refinement', 'seed':6032026,
 'data_sha256':hashes,'source_sha256':sha(SRC),'source':'nvidia/OpenCodeInstruct revision 8f3ba5bafe4d6e8db46082cf7ae6741bc370604d CC-BY-4.0','excluded_prior_task_ids':len(seen),'prior_source_groups':len(prior),'n_train_candidates':200,'n_causal_dev':16,'n_selection_dev':24,'n_test':40,
 'split_limitations':'Function-level Python only, including single-function seeds originally categorized as agentic; no agentic evaluation. Disjoint existing source groups, function names and 4-gram Jaccard <=0.55; no guarantee of semantic or pretrained-model decontamination. Previous V5 fact suite is a reused regression test.',
 'layers':[[11,7],[19,15],[27,19],[31,23]],'budgets':[128,256],'causal_group_size':64,'generation_budget':256,'batch_size':8,'train_steps':120,'max_answer_tokens':256,
 'docker_image':'python@sha256:4840d514c583a4d3d8cad3940e68dee6f0f6f3635c12fcd0a3d74c21a5b93a54',
 'causal_gate':'ablation reduces executable pass count vs baseline and matched high-activation control, and increases code CE more than copy CE and control ablation; exact rescue replay on 4 tasks',
 'projection_gate':'projected init better than V5 on dev pass count or gap-code NLL with preservation; shuffled matched-norm projection as control; failed gates imply diagnostic only',
 'selection':'dev pass count > V5, <=1 individual loss on reused V5 preservation and PPL <=1.05 V5 and original; choose higher code pass then fewer losses then lower PPL then smaller budget. Final same gates, claim neuron advantage only vs matched native and shuffled arms. Report uncertainty and limitations.',
 'controls':'original 0.8B, V5, teacher, direct projected 128/256, projected+refined, shuffled+refined, native sparse SFT same selected unit indices and updates; no teacher activation in native arm',
 'evaluation':'greedy max 256 tokens, fixed batch size, same prompt/scorer; generated code only inside disposable nonprivileged pinned CPU Docker, no network/read-only, limits; strict parse and all 10 source tests; no official SWE-Pro score.',
 'baseline_v5_sha256':sha(V/'runs/v5_step350.npz')}
save('protocol.json',proto)
print(json.dumps(proto))
