"""Audit raw evidence and score the frozen contrasts. Reads keys only after completion."""
from collections import Counter, defaultdict
from datetime import datetime
import math
import numpy as np
from design import *
from grade import normalize, extract, vote
from tasks import fingerprint

REGISTRATION="062545352b3ce99c61876d258609b7f08c0997fc8c2a140c619ea784f161137b"
STUDENTS=("standard0","structured0","standard_vote","structured_vote","parent",*TARGETED)

def read_raw(study):
    check(sha(RUN/"protocol.json")==REGISTRATION)
    check(all((RUN/"raw"/str(shard)/"completed.json").exists() for shard in range(2)),
          "Both GPU shards must finish first")
    verify(study)
    registered=datetime.fromisoformat(study["registered_utc"])
    prompts=read(RUN/"questions.json")
    q={r["id"]:r for r in prompts}
    check(len(q)==len(prompts)==440)
    check(all(fingerprint(r["question"])==k and set(r)=={"id","form","question","shard"} for k,r in q.items()))
    raw=defaultdict(dict)
    audit=[]
    digests={}
    for shard in (0,1):
        path=RUN/"raw"/str(shard)
        meta=read(path/"runtime.json")
        end=read(path/"completed.json")
        check(meta["protocol"]==end["protocol"]==REGISTRATION)
        check(meta["shard"]==end["shard"]==shard)
        check(set(end["arm_order"])==set(ARMS) and len(end["arm_order"])==len(ARMS))
        finished=datetime.fromisoformat(end["completed"])
        check(registered<datetime.fromisoformat(meta["started"])<=finished)
        smoke=read(path/"smoke.json")
        check(smoke[0]==smoke[-1] and [x["student"] for x in smoke]==["frozen","parent",*TARGETED,"frozen"])
        checks=[extract(x["text"],"int","stop")=="5" for x in smoke]
        ids=[k for pack in meta["packs"] for k in pack]
        check(len(ids)==len(set(ids))==220 and set(ids)=={k for k,r in q.items() if r["shard"]==shard})
        expected={"completed.json","runtime.json","smoke.json"}
        seconds=0
        for arm,(student,style,i) in ARMS.items():
            hooks=dict(parent=student!="frozen",targeted=student in TARGETED,weight_patch=False)
            for j,pack in enumerate(meta["packs"]):
                name=f"{arm}/{j:02d}.json"
                expected.add(name)
                data=read(path/name)
                check((data["protocol"],data["arm"],data["batch"],data["shard"],data["hooks"])==
                      (REGISTRATION,arm,j,shard,hooks),name)
                check(registered<datetime.fromisoformat(data["finished"])<=finished)
                check([r["id"] for r in data["rows"]]==pack)
                check(len(pack)<=SETTINGS["max_num_seqs"] and
                      sum(r["prompt_tokens"] for r in data["rows"])<=SETTINGS["max_num_batched_tokens"])
                seconds+=data["seconds"]
                for row in data["rows"]:
                    k=row["id"]
                    check(row["seed"]==seed_for(k,i) and arm not in raw[k])
                    check(0<row["tokens"]<=LIMIT and 0<row["prompt_tokens"]<=SETTINGS["max_model_len"]-LIMIT)
                    check(row["finish"]=="stop" or (row["finish"]=="length" and row["tokens"]==LIMIT))
                    raw[k][arm]=row
        check({str(f.relative_to(path)) for f in path.rglob("*.json")}==expected)
        digests.update({f"{shard}/{n}":sha(path/n) for n in sorted(expected)})
        audit.append(dict(gpu=meta["gpu"],shard=shard,started=meta["started"],completed=end["completed"],
                          decoding_seconds=round(seconds,2),smoke_correct=checks,base_hook_replay=True,
                          packages=meta["packages"]))
    check(set(raw)==set(q) and all(set(arms)==set(ARMS) for arms in raw.values()))
    for arms in raw.values():
        for style in STYLES:
            check(len({arms[a]["prompt_tokens"] for a,v in ARMS.items() if v[1]==style})==1)
    keys=read(RUN/"key.json")
    check(len(keys)==len(raw) and {r["id"] for r in keys}==set(raw))
    check(Counter(r["family"] for r in keys)==study["counts"])
    check(all(q[r["id"]]["form"]==r["form"] for r in keys))
    return keys,raw,dict(shards=audit,files=digests,registration=REGISTRATION)

def grade_one(key,arms):
    form=key["form"]
    gold=normalize(key["answer"],form)
    check(gold is not None)
    results={}
    for arm in (*ARMS,"standard_vote","structured_vote"):
        group=([arm] if arm in ARMS else [arm.split("_")[0]+str(j) for j in range(3)])
        generations=[arms[a] for a in group]
        def decision(strict):
            return vote([extract(o["text"],form,o["finish"],strict) for o in generations])
        pred=decision(False)
        strict=decision(True)
        results[arm]=dict(answer=pred,correct=pred==gold,strict_answer=strict,strict_correct=strict==gold,
                          caps=sum(o["finish"]=="length" for o in generations),
                          tokens=sum(o["tokens"] for o in generations),prompts=sum(o["prompt_tokens"] for o in generations))
    return dict(id=key["id"],family=key["family"],split=key["split"],gold=gold,results=results)

def summary(cases,arm):
    s=[x["results"][arm] for x in cases]
    return dict(n=len(s),correct=sum(r["correct"] for r in s),strict=sum(r["strict_correct"] for r in s),
                parsed=sum(r["answer"] is not None for r in s),caps=sum(r["caps"] for r in s),
                tokens=sum(r["tokens"] for r in s),prompt_tokens=sum(r["prompts"] for r in s))

def exact(w,l):
    n=w+l
    return sum(math.comb(n,i) for i in range(w,n+1))/2**n

def holm(pvalues):
    n=len(pvalues)
    adjusted=[0.0]*n
    running=0.0
    for j,i in enumerate(sorted(range(n),key=pvalues.__getitem__)):
        running=max(running,min(1.0,(n-j)*pvalues[i]))
        adjusted[i]=running
    return adjusted

def paired(cases,arm,ref,rng):
    by=defaultdict(list)
    strict_net=shared_net=shared=0
    for row in cases:
        a,b=row["results"][arm],row["results"][ref]
        delta=int(a["correct"])-int(b["correct"])
        by[row["family"]].append(delta)
        strict_net+=int(a["strict_correct"])-int(b["strict_correct"])
        if a["answer"] is not None and b["answer"] is not None:
            shared+=1
            shared_net+=delta
    win=sum(x.count(1) for x in by.values())
    loss=sum(x.count(-1) for x in by.values())
    boot=np.zeros(20000,dtype=int)
    for f in sorted(by):
        x=np.array(by[f],dtype=np.int8)
        boot+=rng.choice(x,size=(len(boot),len(x)),replace=True).sum(1)
    interval=np.quantile(boot*100./len(cases),[.025,.975])
    net={k:sum(v) for k,v in sorted(by.items())}
    return dict(candidate=arm,reference=ref,n=len(cases),wins=win,losses=loss,
                delta_pp=100*(win-loss)/len(cases),ci95_pp=interval.tolist(),p=exact(win,loss),
                family_net=net,families_up=sum(x>0 for x in net.values()),strict_net=strict_net,
                both_parsed=shared,both_parsed_net=shared_net)

def decide(fresh,external):
    p1=holm([r["p"] for r in fresh])
    p2=holm([max(a["p"],b["p"]) for a,b in zip(fresh,external,strict=True)])
    for j,(a,b) in enumerate(zip(fresh,external,strict=True)):
        check([a["candidate"],a["reference"]]==[b["candidate"],b["reference"]]==CONTRASTS[j])
        def robust(x):
            return x["families_up"]>=4 and x["strict_net"]>0 and x["both_parsed_net"]>0
        a["holm"]=p1[j]
        a["pass"]=a["delta_pp"]>=5 and p1[j]<=.05 and robust(a)
        b["replication_holm"]=p2[j]
        b["replicated"]=a["pass"] and p2[j]<=.05 and robust(b)

def analyze(graded,study):
    rng=np.random.default_rng(DECISIONS["bootstrap_seed"])
    result={}
    for split in ("fresh","bbh"):
        cases=[r for r in graded if r["split"]==split]
        check(len(cases)==(240 if split=="fresh" else 200))
        families=sorted(set(r["family"] for r in cases))
        result[split]=dict(scores={k:summary(cases,k) for k in (*ARMS,"standard_vote","structured_vote")},
            families={f:{a:summary([r for r in cases if r["family"]==f],a) for a in STUDENTS} for f in families},
            comparisons=[paired(cases,a,b,rng) for a,b in CONTRASTS])
    decide(result["fresh"]["comparisons"],result["bbh"]["comparisons"])
    result["replicated_contrasts"]=[c["candidate"]+" vs "+c["reference"] for c in result["bbh"]["comparisons"] if c["replicated"]]
    result["causal_gates"]=study["gates"]
    result["transfer_supported"]=all(study["gates"].values()) and all(c["replicated"] for c in result["bbh"]["comparisons"][4:])
    return result

def evaluate():
    study=read(RUN/"protocol.json")
    keys,raw,audit=read_raw(study)
    graded=[grade_one(k,raw[k["id"]]) for k in keys]
    result=analyze(graded,study)
    save(RUN/"audit.json",audit)
    save(RUN/"scored.json",graded)
    save(RUN/"results.json",result)
    for split in ("fresh","bbh"):
        print(split,{k:result[split]["scores"][k]["correct"] for k in STUDENTS})
    print("Replicated",result["replicated_contrasts"],"transfer",result["transfer_supported"])
    return result

if __name__=="__main__":
    evaluate()
