"""Cross-pair activation alignment and signed next-token preferences. Exploratory diagnostics."""
import sys
import numpy as np
from design import read, save, sha, check, ROOT, RUN, V23, TARGETED

P=RUN/"probe"
REFERENCE=P/"reference.json"
RECEIPT="44e4f786edf7638de255ff6105a641be4894f0441a4c87225d6157027df4e245"
PUBLIC_SPEC="320d45d7bb3f78776e9a4295c5b3a9e6f818e0a7e322457c66612fcb52182c28"
ARCHIVED_WORKER="a27e8c2d5f7baf3fd4e3fc2454f096f8d4b4330fbc934510d812d4416fc852dd"

def make_reference():
    spec=read(P/"spec.json")
    check(sha(P/"spec.json")==PUBLIC_SPEC)
    check(sha(V23/"student_bridge.json")==spec["bridge"])
    check(sha(V23/"teacher_pairs.npz")==spec["teacher_pairs"])
    bridge=read(V23/"student_bridge.json")
    teacher=read(V23/"teacher_scan.json")
    check(bridge["inputs"]["teacher_sha256"]==sha(V23/"teacher_scan.json"))
    check([x["id"] for x in bridge["confirmation"]]==[x["id"] for x in spec["rows"]])
    projected={}
    # Replay exactly the donor transformation used by training_examples in v23/fit_math.py.
    with np.load(V23/"teacher_pairs.npz",allow_pickle=False) as tensors:
        for lid,fit in bridge["mapping"].items():
            check(spec["groups"][lid]==fit["channels"])
            data=np.array([[tensors[r["id"]+"."+str(side)][fit["teacher_index"]] for side in (0,1)]
                           for r in spec["rows"]],dtype=np.float64)
            z=((data-np.array(fit["teacher_level_mean"]))/np.array(fit["x_std"])).clip(-5,5)
            target=.5*np.tanh(z@np.array(fit["coefficient"]))*np.array(fit["y_std"])
            projected[lid]=(target[:,0]-target[:,1]).tolist()
    parent=[[x["clean"],x["corrupt"]] for x in bridge["confirmation"]]
    save(REFERENCE,dict(parent=parent,target=projected,teacher_effects=teacher["effects"],
                        student_effects=bridge["effects"],spec=RECEIPT))

def cosine(a,b):
    denom=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    return np.divide((a*b).sum(axis=1),denom,out=np.zeros(len(a)),where=denom>0)

def compare(x,draws):
    boot=x[draws].mean(axis=1)
    low,high=np.quantile(boot,[.025,.975])
    # Four contrasts, one-sided Bonferroni for the diagnostic decision.
    return dict(mean=float(x.mean()),ci95=[float(low),float(high)],lower_adjusted=float(np.quantile(boot,.05/4)),
                wins=int((x>0).sum()),losses=int((x<0).sum()))

def score(path, *, persist=True):
    result=read(path)
    ref=read(REFERENCE)
    spec=read(P/"spec.json")
    check(sha(P/"spec.json")==PUBLIC_SPEC and ref["spec"]==RECEIPT)
    if result["spec"]==RECEIPT:
        # The original CPU outputs retain the original worker and specification digests.
        check(result["worker"]==ARCHIVED_WORKER)
    else:
        check(result["spec"]==PUBLIC_SPEC and result["worker"]==sha(ROOT/"probe_worker.py"))
    historic=np.array(ref["parent"])
    actual=np.array(result["margins"]["parent"])
    families=np.array([r["family"] for r in spec["rows"]])
    check(len(families)==64 and len(set(families))==4)
    audit=dict(correlation=float(np.corrcoef(actual.ravel(),historic.ravel())[0,1]),
               exact=int((actual==historic).sum()),n=actual.size,
               mean_absolute_difference=float(abs(actual-historic).mean()),
               max_absolute_difference=float(abs(actual-historic).max()),
               preference_changes=int((np.sign(actual)!=np.sign(historic)).sum()))
    stats={}
    margin={}
    sims={}
    codes={}
    for arm in ("parent",*TARGETED):
        m=np.array(result["margins"][arm])
        check(m.shape==(64,2) and np.isfinite(m).all())
        oriented=m*[1,-1]
        margin[arm]=oriented.mean(axis=1)
        stats[arm]=dict(mean_signed_margin=float(margin[arm].mean()),
                        positive=int((oriented>0).sum()),both=int((oriented>0).all(1).sum()),
                        ties=int((oriented==0).sum()))
        if arm=="parent":
            continue
        values={}
        for lid,targets in ref["target"].items():
            residual=np.array(result["residuals"][arm][lid])
            check(residual.shape==(128,64) and np.isfinite(residual).all())
            delta=residual[::2]-residual[1::2]
            t=np.array(targets)
            check(t.shape==delta.shape)
            values[lid]=cosine(delta,t)
        sims[arm]=np.mean(list(values.values()),axis=0)
        stats[arm].update(cosine=float(sims[arm].mean()),
                          layer_cosine={k:float(v.mean()) for k,v in values.items()})
    rng=np.random.default_rng(28121611)
    draws=np.concatenate([rng.choice(indices,size=(20000,len(indices)),replace=True)
                          for indices in (np.flatnonzero(families==f) for f in sorted(set(families)))],axis=1)
    contrasts={}
    for control in ("traces","shuffled"):
        for label,metric in (("cosine",sims),("margin",margin)):
            contrasts[label+"_vs_"+control]=compare(metric["aligned"]-metric[control],draws)
    # Numerical agreement is a quality check, never a mechanism claim.
    close=audit["correlation"]>=.98 and audit["preference_changes"]<=6
    report=dict(device=result["device"],worker_seconds=result["seconds"],raw_sha256=sha(path),
                reference_sha256=sha(REFERENCE),parent_replay=audit,summary=stats,contrasts=contrasts,
                parent_check=close,aligned_vs_parent_margin=compare(margin["aligned"]-margin["parent"],draws),
                diagnostic_support=close and all(x["lower_adjusted"]>0 for x in contrasts.values()))
    if persist:
        save(path.with_name(path.stem+"_report.json"),report)
    return report

if __name__=="__main__":
    if sys.argv[1]=="reference":
        make_reference()
        print(sha(REFERENCE))
    else:
        x=score(P/sys.argv[1])
        print(x["parent_replay"],x["summary"],x["contrasts"],x["diagnostic_support"])
