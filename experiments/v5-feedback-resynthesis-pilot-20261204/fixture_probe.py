"""Use previously exposed V11-r2 cases solely as engineering regression fixtures."""
from pathlib import Path
import json,re,ast,concurrent.futures
from sandbox import Sandbox
ROOT=Path(__file__).resolve().parent
P=ROOT.parent/'qwen35-transfer-v11-r2-feedback-20261204'
def main():
 rows=json.loads((P/'runs/frozen_dev_cohort.json').read_text())
 old=json.loads((P/'runs/v5_resynthesis_feedback.json').read_text())['predictions']
 assert [x['id'] for x in rows]==[x['id'] for x in old]
 b=Sandbox({'sandbox':{'image':'python@sha256:4840d514c583a4d3d8cad3940e68dee6f0f6f3635c12fcd0a3d74c21a5b93a54','timeout_seconds':20}})
 def grade(pair):
  r,o=pair;name=re.search(r'def\s+(\w+)',r['signature']).group(1)
  tests=list(r['tests'][:3]);extra=[]
  if name=='format_time':extra=['assert format_time(86400) == "00:00:00"']
  if name=='generate_random_word':extra=['_word=generate_random_word(100)\nassert type(_word) is str and len(_word)==100 and all("a" <= c <= "z" for c in _word)']
  if not o.get('code'):
   return {'id':r['id'],'function':name,'prior_visible_pass':o['visible_passed'],'current_public_pass':False,'parse_rejection':True,'extra':extra}
  res=b.validate({'solution.py':o['code']},tests+extra)
  resource=res.get('resource_failure')
  assert not res.get('error') or resource in ('memory','timeout'),(name,res)
  return {'id':r['id'],'function':name,'prior_visible_pass':o['visible_passed'],'current_public_pass':res['passed'],'extra':extra,'receipt':res}
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as e:r=list(e.map(grade,zip(rows,old)))
 caught=[x['function'] for x in r if x['extra'] and x['prior_visible_pass'] and not x['current_public_pass']]
 assert set(caught)=={'format_time','generate_random_word'}
 o={'scope':'historical saved code regrade on public engineering checks; no new model outputs; revised public suites are not the original benchmark','n':len(r),'old_visible_pass':sum(x['prior_visible_pass'] for x in r),'augmented_public_pass':sum(x['current_public_pass'] for x in r),'newly_detected':caught,'rows':r}
 (ROOT/'runs/fixture_probe.json').write_text(json.dumps(o,indent=2)+'\n')
 print({k:v for k,v in o.items() if k!='rows'})
if __name__=='__main__':main()
