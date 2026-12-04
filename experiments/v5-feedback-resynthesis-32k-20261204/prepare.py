"""Preflight references and external faulty examples in the existing pinned sandbox."""
from pathlib import Path
import ast,json,hashlib,concurrent.futures
from controller import *
from sandbox import Sandbox
ROOT=Path(__file__).resolve().parent;RUN=ROOT/'runs'
def write(name,x):
 p=ROOT/name
 assert not p.exists(),p
 p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
IMAGE='python@sha256:4840d514c583a4d3d8cad3940e68dee6f0f6f3635c12fcd0a3d74c21a5b93a54'
box=Sandbox({'sandbox':{'image':IMAGE,'timeout_seconds':20}})
def test_ref(r):
 c={k:r[k] for k in ('id','family','source','signature','spec','public')}
 x=receipt_from_result(c,r['reference'],r['reference'],0,box)
 h=dict(c,public=r['withheld'])
 y=receipt_from_result(h,r['reference'],r['reference'],0,box)
 z=receipt_from_result(c,r['faulty'],r['faulty'],0,box)
 return {'id':r['id'],'reference_public':x,'reference_withheld':y,'faulty_public':z}
def main():
 rows=json.loads((ROOT/'contracts.json').read_text())
 pubs,hidden,refs=split_contracts(rows)
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as e:
  receipts=list(e.map(test_ref,rows))
 # Retain diagnostic evidence if a human-authored test fails, never silently
 # change expectations or remove a family after model generation.
 write('runs/preflight.json',receipts)
 bad=[(r['id'],r['reference_public']['passed'],r['reference_withheld']['passed'],r['faulty_public']['passed']) for r in receipts if not(r['reference_public']['passed'] and r['reference_withheld']['passed'] and not r['faulty_public']['passed'] and not r['faulty_public']['infrastructure'])]
 print('PREFLIGHT',len(receipts),'bad',bad,flush=True)
 assert not bad,bad
 write('public_contracts.json',pubs);write('withheld_grading.json',hidden);write('reference_candidates.json',refs)
 p={'version':'feedback-resynthesis-32k-20261204','scope':'Same20 hand-authored development families as512-token pilot; no new weights, no independent confirmation or SWE-Pro claim','seed':20261204,'generation_budget':32768,'max_answer_tokens':32768,'batch_size':4,'max_source_characters':262144,'docker_image':IMAGE,'baseline_v5_sha256':'d02160a06a59be3203295ccee6225c5b7ed29d8f3808343ab913f0e8dc0f3960','data_sha256':{n:sha(ROOT/(n+'.json')) for n in ('public_contracts','withheld_grading','reference_candidates')},'source_hashes':{n:sha(ROOT/n) for n in ('contracts.json','PLAN_PROTOCOL.json','controller.py','sandbox.py','pilot_common.py','build_contracts.py','prepare.py')},'factorial':{'checkpoints':['original','v5'],'candidate_present':[False,True],'feedback_present':[False,True],'decoding':'greedy batch4, 32768 new tokens, same external faulty code/receipt'},'workflow':{'checkpoints':['original','v5'],'feedback':[False,True],'max_candidates':3,'max_new_tokens':32768,'total_generation_cap':98304,'temperature':0.6,'top_p':0.95,'top_k':20,'rng':'per-task per-attempt singleton, common seeds','selection':'public pass/count/resource/validity/earliest; withheld after all selections frozen','input_cap':4096,'feedback_cap':768},'teacher_reference':'one matched deterministic fresh-feedback arm, diagnostic reference only','reserved_original_V11_sealed':'not read','confirmatory_claim':False}
 write('protocol.json',p)
 print('PREPARED',len(pubs),'contract families and',sum(len(v) for v in hidden.values()),'withheld typed cases',flush=True)
if __name__=='__main__':main()
