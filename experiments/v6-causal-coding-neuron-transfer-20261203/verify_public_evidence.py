"""Check released evidence without models, CUDA, or executing generated code."""
from pathlib import Path
import collections,hashlib,json
R=Path(__file__).resolve().parent
RUN=R/'runs'
def read(p):return json.loads(p.read_text())
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4<<20),b''):h.update(b)
 return h.hexdigest()
def manifest(p):
 return dict((n,h) for h,n in (line.split('  ',1) for line in p.read_text().splitlines() if line))
def main():
 import numpy as np
 p=read(R/'protocol.json')
 for n,h in p['data_sha256'].items():assert digest(R/(n+'.json'))==h,n
 assert digest(R/'fresh_preservation.json')==read(R/'supplemental_protocol.json')['fresh_preservation_sha256']
 assert digest(R/'v5_reference/runs/v5_step350.npz')==p['baseline_v5_sha256']
 original=manifest(R/'ORIGINAL_RUN_SHA256SUMS.txt')
 omitted={'runs/teacher_alignment.npz','runs/student_alignment.npz','runs/maps.npz','runs/integrity_audit.log','runs/report_build.log'}
 modified={'README.md','pilot_common.py','audit.py','build_data.py'}
 assert len(original)==95 and omitted|modified<=set(original)
 preserved=0
 for n,h in original.items():
  if n in omitted:assert not (R/n).exists() or digest(R/n)==h
  elif n not in modified:
   assert digest(R/n)==h,n;preserved+=1
 report=read(RUN/'FINAL_REPORT.json');selection=read(RUN/'frozen_selection.json')
 assert report['complete'] and not report['promote'] and not report['teacher_neuron_advantage_demonstrated']
 assert report['selection']==selection and not selection['dev_eligible']
 assert selection['sealed_test_sha256']==p['data_sha256']['sealed_test']
 assert report['original_hashes_verified']
 for n,h in selection['patch_sha256'].items():assert digest(RUN/(n+'.npz'))==h,n
 assert digest(RUN/'teacher_neurons.npz')==read(RUN/'teacher_profile.json')['sha256']
 align=read(RUN/'alignment_report.json')
 for n,h in align['patch_sha256'].items():assert digest(RUN/(n+'.npz'))==h,n
 # Retain original hashes for the omitted maps and captured activations.
 assert align['maps_sha256']==original['runs/maps.npz']
 for n in ('teacher','student'):
  assert read(RUN/(n+'_alignment_receipt.json'))['sha256']==original['runs/'+n+'_alignment.npz']
 ids={x['id'] for x in read(R/'sealed_test.json')}
 freshids={x['id'] for x in read(R/'fresh_preservation.json')['cases']}
 rows={}
 for n,v in report['counts'].items():
  file='teacher_test.json' if n=='teacher' else n+'_test_code.json'
  raw=read(RUN/file)
  assert raw['complete'] and raw['total']==len(ids)==40
  a=raw['predictions'];assert {x['id'] for x in a}==ids and len(a)==len(ids)
  assert sum(bool(x['passed']) for x in a)==v['code']['passed']==raw['passed']
  rows[n]={x['id']:bool(x['passed']) for x in a}
  pres=read(RUN/(n+'_test_pres.json'));a=pres['predictions']
  assert len(a)==84 and sum(x['correct'] for x in a if x['fact_id'])==v['preservation']['facts']==pres['facts']
  assert sum(x['correct'] for x in a if not x['fact_id'])==v['preservation']['controls']==pres['controls']
  assert pres['ppl']==v['preservation']['ppl']
  fresh=read(RUN/(n+'_test_fresh_pres.json'))
  a=fresh['predictions'];assert len(a)==66 and {x['id'] for x in a}==freshids
  assert sum(x['correct'] for x in a if x['fact_id'])==report['fresh_preservation'][n]['facts']
  assert sum(x['correct'] for x in a if not x['fact_id'])==report['fresh_preservation'][n]['controls']
 base=rows['v5'];gap=[k for k in ids if rows['teacher'][k] and not base[k]]
 assert len(gap)==report['teacher_gap']['n']
 for n,v in report['paired_vs_v5'].items():
  a=rows[n];plus=sum(a[k] and not base[k] for k in ids);minus=sum(base[k] and not a[k] for k in ids)
  assert (plus,minus)==(v['recoveries'],v['regressions'])
  assert abs((plus-minus)/len(ids)*100-v['delta_pp'])<1e-8
  assert sum(a[k] for k in gap)==report['teacher_gap']['recoveries'][n]
 # Check the compact patches and protected V5 unit inventory.
 with np.load(R/'v5_reference/runs/v5_step350.npz',allow_pickle=False) as v:
  protected=set(v['units'].tolist())
 assert len(protected)==54
 audit=read(RUN/'integrity_audit.json')
 for r in audit['patch_records']:
  file=RUN/(r['name']+'.npz');assert digest(file)==r['sha256']
  with np.load(file,allow_pickle=False) as a:
   total=0
   for _,layer in p['layers']:
    j=a[f'{layer}_ids'];g=a[f'{layer}_g'];u=a[f'{layer}_u'];w=a[f'{layer}_w']
    assert len(j)==len(set(j.tolist())) and j.min()>=0 and j.max()<3584
    assert layer!=23 or not protected.intersection(j.tolist())
    assert g.shape==u.shape==(len(j),1024) and w.shape==(1024,len(j))
    assert all(np.isfinite(x).all() for x in (g,u,w));total+=len(j)
   assert total==r['units']
 replay=read(RUN/'fresh_replay.json')
 assert replay['all_exact'] and sum(v['exact'] for v in replay['results'].values())==24
 print(json.dumps({'verified':True,'original_files_preserved':preserved,'original_omitted':len(omitted),'original_public_copy_modified':len(modified),'sealed_code_arms':len(rows),'sealed_code_predictions':len(ids)*len(rows),'patches':len(audit['patch_records']),'protected_v5_units':len(protected),'fresh_replay_exact':24,'promote':False},indent=2))
if __name__=='__main__':main()
