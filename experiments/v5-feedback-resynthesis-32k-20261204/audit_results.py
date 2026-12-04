"""Offline verification of the measured pilot: no CUDA, no candidate execution."""
from pathlib import Path
import hashlib,json,re,math
from controller import hash_obj,hash_text,choose,build_prompt,seed_for
R=Path(__file__).resolve().parent;RUN=R/'runs'
def j(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=j(R/'protocol.json');report=j(RUN/'FINAL_REPORT.json');frozen=j(RUN/'frozen_public_selection.json')
 assert report['complete'] and not report['promote'] and not report['weight_patch_written']
 assert report['original_checkpoints_unchanged'] and report['v5_protected']
 for n,h in p['source_hashes'].items():assert sha(R/n)==h,n
 for n,h in p['data_sha256'].items():assert sha(R/(n+'.json'))==h,n
 assert sha(RUN/'frozen_public_selection.json')==report['public_selection_sha256']
 assert frozen['selected_before_withheld_scoring'] and frozen['withheld_sha256']==p['data_sha256']['withheld_grading']
 info=j(RUN/'run_info.json');assert info['protocol_sha256']==sha(R/'protocol.json') and info['runner_sha256']==sha(R/'run_pilot.py')
 c={r['id']:r for r in j(R/'public_contracts.json')};h=j(R/'withheld_grading.json');refs=j(R/'reference_candidates.json')
 external={r['id']:r['faulty_public'] for r in j(RUN/'preflight.json')}
 assert len(c)==20
 for r in j(RUN/'preflight.json'):
  assert r['reference_public']['passed'] and r['reference_withheld']['passed'] and not r['faulty_public']['passed']
 rows={};attempts=0;hidden_evaluations=0;public_calls=0;shared=0
 for n,m in report['arms'].items():
  a=j(RUN/(n+'_final.json'));f=frozen['arms'][n]
  assert len(a['rows'])==len(c)==len(f) and a['complete']
  assert [r['id'] for r in a['rows']]==list(c)==[x['id'] for x in f]
  rows[n]={}
  for r,s in zip(a['rows'],f):
   id=r['id'];ct=c[id];at=r['attempts'];sel=r['selected']
   assert sel==next(x for x in at if x['attempt']==s['attempt'])
   assert sel['raw_sha256']==s['raw_sha256']==hash_text(sel['raw'])
   assert hash_obj(sel['receipt'])==s['public_receipt_sha256']
   assert sel['receipt']['candidate_sha256']==s['candidate_sha256']
   assert choose([x['receipt'] for x in at])==sel['receipt']
   assert [x['attempt'] for x in at]==list(range(1,len(at)+1))
   assert 1<=len(at)<=(3 if '_workflow_' in n else 1)
   assert sum(x['output_tokens'] for x in at)<=p['workflow']['total_generation_cap']
   for i,x in enumerate(at):
    rr=x['receipt'];assert not rr['infrastructure']
    assert x['raw_sha256']==hash_text(x['raw'])==rr['raw_sha256']
    assert rr['candidate_sha256']==hash_text(x['code'] if x['code'] is not None else x['raw'])
    assert rr['suite_sha256']==hash_obj(ct['public'])
    assert rr['task_id']==id and rr['attempt']==x['attempt']
    assert x['prompt_sha256']==hash_text(x['prompt']) and x['output_tokens']<=p['generation_budget'] and x['input_tokens']<=4096
    if '_workflow_' in n:
     assert x['sampled'] and x['seed']==seed_for(id,i+1)
     ptxt=build_prompt(ct,receipt=at[i-1]['receipt'] if i and n.endswith('_feedback') else None,history=[z['receipt'] for z in at[:max(0,i-1)]])
     if i:assert not at[i-1]['receipt']['passed']
    else:
     assert not x['sampled'] and i==0
     ptxt=build_prompt(ct,refs[id]['faulty'] if '_anchored_' in n else None,external[id] if n.endswith('_feedback') else None)
    assert x['prompt']==ptxt,(n,id,i)
    attempts+=1;public_calls+=int(x['code'] is not None);shared+=int(x.get('shared_initial',False))
   if r['receipt'] is not None:
    assert r['receipt']['suite_sha256']==hash_obj(h[id]) and r['receipt']['candidate_sha256']==sel['receipt']['candidate_sha256']
    assert not r['receipt']['infrastructure'];hidden_evaluations+=1
    assert r['passed']==(sel['receipt']['passed'] and r['receipt']['passed'])
   else:assert sel['code'] is None and not r['passed']
   rows[n][id]=r['passed']
  assert sum(rows[n].values())==m['passed']==a['metrics']['passed']
  assert sum(x['selected']['receipt']['passed'] for x in a['rows'])==m['public_passed']
 for role in ('original','v5'):
  x=j(RUN/(role+'_workflow_feedback_final.json'))['rows'];y=j(RUN/(role+'_workflow_restart_final.json'))['rows']
  for a,b in zip(x,y):
   assert a['attempts'][0]['raw_sha256']==b['attempts'][0]['raw_sha256']
   assert a['attempts'][0]['seed']==b['attempts'][0]['seed']
 def paired(a,b,key):
  x,y=rows[a],rows[b];w=sum(y[i] and not x[i] for i in x);l=sum(x[i] and not y[i] for i in x)
  p=report['paired'][key];assert (p['wins'],p['losses'],p['ties'])==(w,l,len(x)-w-l)
  assert abs(p['delta_pp']-100*(w-l)/len(x))<1e-8
 for role in ('original','v5'):
  paired(role+'_workflow_restart',role+'_workflow_feedback',role+'_feedback_vs_restart')
  paired(role+'_factorial_fresh_none',role+'_factorial_fresh_feedback',role+'_fresh_feedback_effect')
  paired(role+'_factorial_anchored_feedback',role+'_factorial_fresh_feedback',role+'_fresh_vs_anchored_feedback')
 paired('original_workflow_feedback','v5_workflow_feedback','v5_vs_original_workflow')
 f=j(RUN/'fixture_probe.json');assert f['n']==17 and set(f['newly_detected'])=={'format_time','generate_random_word'}
 out={'verified':True,'scope':'Offline hashes, selection reconstruction, prompt provenance, raw and receipt hashes, scoring cardinality, paired comparisons; no inference replay or execution regrade','arms':len(rows),'tasks':len(c),'selected_programs':len(rows)*len(c),'logical_attempts':attempts,'logical_public_sandbox_calls':public_calls,'selected_withheld_sandbox_calls':hidden_evaluations,'shared_initial_entries':shared,'historical_fixtures':17,'weights_unchanged':True}
 (RUN/'integrity_audit.json').write_text(json.dumps(out,indent=2)+'\n')
 print(json.dumps(out,indent=2))
if __name__=='__main__':main()
