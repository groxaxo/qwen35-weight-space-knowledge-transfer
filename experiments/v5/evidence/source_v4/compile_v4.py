from pathlib import Path
import sys,json,time
import numpy as np
SRC=Path('/example/work/work/qwen35-transfer-v3-20261203')
R=Path(__file__).resolve().parent
sys.path.insert(0,str(SRC))
from common import read_json,load_npz,atomic_npz,atomic_json,digest
from keyed_memory import compile_keyed_memory,bf16_round
from fit_memories import memory_hash
def main():
    start=time.monotonic()
    receipt=read_json(R/'capture_report.json')
    assert receipt['complete'] and receipt['model_weights_unchanged']
    old=load_npz(SRC/'runs/oracle_targets.npz')
    oracle=read_json(SRC/'runs/oracle_results.json')
    old_X=old['X_L23'].astype(np.float32)
    old_D=old['native_L23'].astype(np.float32)
    old_labels=[row.get('group_id',row['id']) for row in oracle['rows']]
    new=load_npz(R/'v4_capture.npz')
    extra_X=new['X'];extra_D=new['D']; extra_labels=list(new['groups'].tolist())
    assert len(old_X)==72 and len(old_labels)==72 and len(new['X'])==receipt['rows']
    assert old_X.shape[1]==extra_X.shape[1]==1024
    all_X=np.concatenate((old_X,extra_X))
    all_D=np.concatenate((old_D,extra_D))
    groups=old_labels+extra_labels
    anchors=old['anchors_X_L23'].astype(np.float32)
    source=load_npz(SRC/'runs/base_mlp_L23.npz')
    config=read_json(SRC/'experiment.json')
    assert len(set(groups))==18
    variants=[
      {'id':'v4_multiform_1unit','units':1,'dose':0.75,'locality':10.,'ridge':0.01,'target':'local'},
      {'id':'v4_multiform_2unit','units':2,'dose':0.75,'locality':10.,'ridge':0.01,'target':'local'},
      {'id':'v4_multiform_3unit','units':3,'dose':0.75,'locality':10.,'ridge':0.01,'target':'local'},
      {'id':'v4_multiform_2unit_conservative','units':2,'dose':0.6,'locality':18.,'ridge':0.01,'target':'local'},
      {'id':'v4_multiform_2unit_mean','units':2,'dose':0.75,'locality':10.,'ridge':0.01,'target':'factmean'}]
    (R/'candidates').mkdir(exist_ok=True)
    trained=[]
    for v in variants:
        target=all_D.copy()
        if v['target']=='factmean':
            # Mean per association reduces noisy differences between formats
            by={key:np.mean(all_D[[i for i,g in enumerate(groups) if g==key]],axis=0)
                for key in set(groups)}
            target=np.stack([by[g] for g in groups])
        target*=v['dose']
        r=compile_keyed_memory(all_X,target,groups,anchors,
                               source['gate'],source['up'],source['down'],
                               key_ridge=v['ridge'],locality_weight=v['locality'],
                               alpha=5.,units_per_fact=v['units'],
                               quantize=bf16_round)
        filename=R/'candidates'/(v['id']+'.npz')
        atomic_npz(filename,**{k:r[k] for k in ('units','gate_rows','up_rows','down_columns')})
        entry=dict(v,artifact=str(filename),sha256=digest(filename),memory_hash=memory_hash(r),
                   diagnostics=r['metadata'],rows=len(groups),new_rows=len(extra_X))
        trained.append(entry)
        atomic_json(R/'candidates.json',{'complete':False,'train_old_rows':72,'train_extra_rows':len(extra_X),'models':trained,
                    'original_model_hashes':receipt['details'][0]['fact_id'] if False else read_json(SRC/'runs/base_mlp_L23.json')['weight_sha256']})
        print(json.dumps({'compiled':v['id'],'units':v['units'],'target_error':round(r['metadata']['train_relative_error'],3),
                          'anchor_error':round(r['metadata']['anchor_shift_rmse'],5),'seconds':round(time.monotonic()-start,1)}),flush=True)
    data={'complete':True,'train_old_rows':72,'train_extra_rows':len(extra_X),'models':trained,
          'source_hashes':{'original_oracle_targets':digest(SRC/'runs/oracle_targets.npz'),
                           'v4_capture':digest(R/'v4_capture.npz'),'base_mlp23':digest(SRC/'runs/base_mlp_L23.npz')},
          'no_teacher_tensor_written':True,'no_heldout_prompts_consulted':True}
    atomic_json(R/'candidates.json',data)
if __name__=='__main__':main()
