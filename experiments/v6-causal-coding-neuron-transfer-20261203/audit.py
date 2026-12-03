from pathlib import Path
import os,json,hashlib,math,collections
import numpy as np
from safetensors import safe_open
R=Path(__file__).resolve().parent;V=Path(os.environ.get('CCNT_V5_REFERENCE', str(R/'v5_reference'))).resolve();RUN=R/'runs'
def read(p):return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4<<20),b''):h.update(b)
 return h.hexdigest()
def main():
 P=read(R/'protocol.json')
 for n,h in P['data_sha256'].items():assert sha(R/(n+'.json'))==h,n
 assert sha(R/'fresh_preservation.json')==read(R/'supplemental_protocol.json')['fresh_preservation_sha256']
 ref=read(V/'runs/import_receipt.json')['models']
 for role,dirname in [('student','student08b'),('teacher','teacher4b')]:
  assert {k:sha(V/'models'/dirname/k) for k in ref[role]}==ref[role],role
 assert sha(V/'runs/v5_step350.npz')==P['baseline_v5_sha256']
 with np.load(V/'runs/v5_step350.npz',allow_pickle=False) as f:
  v5ids=f['units'];v5g=f['gate_rows'];v5u=f['up_rows'];v5w=f['down_columns']
 base={}
 for f in (V/'models/student08b').glob('*.safetensors'):
  with safe_open(f,framework='pt',device='cpu') as sf:
   for k in sf.keys():
    for l,s in P['layers']:
     if f'.layers.{s}.mlp.' in k and k.endswith(('gate_proj.weight','up_proj.weight','down_proj.weight')):
      base[(s,k.split('.')[-2])]=sf.get_tensor(k).float().numpy()
 assert len(base)==12
 base[(23,'gate_proj')][v5ids]=v5g;base[(23,'up_proj')][v5ids]=v5u;base[(23,'down_proj')][:,v5ids]=v5w
 names=['direct128','direct256','shuffle128','shuffle256','native128','native256','projected_refined','native_refined','shuffled_refined']
 records=[]
 for name in names:
  path=RUN/(name+'.npz')
  if not path.exists():continue
  with np.load(path,allow_pickle=False) as f:
   r={'name':name,'sha256':sha(path),'units':0,'changed_entries':0,'layers':[]}
   for l,s in P['layers']:
    j=f[f'{s}_ids'];g=f[f'{s}_g'];u=f[f'{s}_u'];w=f[f'{s}_w']
    assert len(set(j.tolist()))==len(j) and 0<=j.min()<=j.max()<3584
    assert s!=23 or not set(v5ids.tolist()).intersection(j.tolist())
    assert g.shape==u.shape==(len(j),1024) and w.shape==(1024,len(j))
    assert all(np.isfinite(x).all() for x in (g,u,w))
    count=sum(int(np.count_nonzero(x!=y)) for x,y in [(g,base[(s,'gate_proj')][j]),(u,base[(s,'up_proj')][j]),(w,base[(s,'down_proj')][:,j])])
    r['units']+=len(j);r['changed_entries']+=count
    r['layers'].append({'layer':s,'units':len(j),'changed_entries':count,'down_rms':float(np.sqrt(np.mean(w*w))),'down_max_abs':float(np.abs(w).max()),'down_norm_ratio_p99':float(np.quantile(np.linalg.norm(w,axis=0)/np.maximum(np.linalg.norm(base[(s,'down_proj')][:,j],axis=0),1e-8),.99))})
   records.append(r)
 if (RUN/'frozen_selection.json').exists():
  s=read(RUN/'frozen_selection.json')
  for n,h in s['patch_sha256'].items():assert sha(RUN/(n+'.npz'))==h,n
 d={'data_and_source_model_hashes_verified':True,'v5_patch_verified':True,'protected_v5_units':len(v5ids),'patch_records':records}
 (RUN/'integrity_audit.json').write_text(json.dumps(d,indent=2)+'\n')
 print(json.dumps(d,indent=2))
if __name__=='__main__':main()
