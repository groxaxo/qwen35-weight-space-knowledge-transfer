"""Generate disjoint panel, calibrate historical-only, score paired traces."""
import argparse, hashlib, json, random, statistics
from collections import Counter, defaultdict
from pathlib import Path
from adaptive import BASE, POLICIES, GRID, execute, decision, route, record
from tasks import fresh, FRESH_SEED
from grade import normalize, vote
from design import save, read

SEED = 28121801
DEV_SEED = 28121603
STYLES = ("standard", "structured")
MARGIN_PP = 2.0
MIN_SAVING = 10.0

def archive(path):
    if path.suffix == ".jsonl":
        return [json.loads(s) for s in path.read_text().splitlines()]
    return read(path)

def metrics(rows, policy, threshold, style):
    ans = {}
    for x in rows:
        draws = [x["results"][style+str(i)] for i in range(3)]
        selected, used = execute(policy, draws.__getitem__, threshold)
        if policy == "conditional3" and selected != x["results"][style+"_vote"]["answer"]:
            raise ValueError("V28 vote mismatch")
        ans[x["id"]] = dict(family=x["family"], correct=selected == x["gold"],
                            answer=selected, attempts=len(used),
                            tokens=sum(r["tokens"] for r in used),
                            input_tokens=sum(r.get("prompts", 0) for r in used))
    return ans

def summary(records):
    r = list(records.values())
    n = len(r)
    return dict(n=n, correct=sum(x["correct"] for x in r),
                accuracy_pct=100*sum(x["correct"] for x in r)/n,
                tokens=sum(x["tokens"] for x in r),
                input_tokens=sum(x["input_tokens"] for x in r),
                attempts=sum(x["attempts"] for x in r),
                second_skipped=sum(x["attempts"]==1 for x in r),
                third_skipped=sum(x["attempts"]<3 for x in r),
                by_family={f:sum(x["correct"] for x in r if x["family"]==f)
                           for f in sorted({x["family"] for x in r})})

def comparison(candidate, base, bootstrap=20000):
    if candidate.keys() != base.keys():
        raise ValueError("unmatched panel")
    by_family = defaultdict(list)
    wins=losses=changed=0
    for k, a in candidate.items():
        b=base[k]
        d=int(a["correct"])-int(b["correct"])
        by_family[a["family"]].append(d)
        wins += d==1
        losses += d==-1
        changed += a["answer"]!=b["answer"]
    n=len(candidate)
    rng=random.Random(28121804)
    draws=sorted(100*sum(sum(rng.choices(ds,k=len(ds))) for ds in by_family.values())/n
                 for _ in range(bootstrap))
    sa,sb=summary(candidate),summary(base)
    return dict(wins=wins, losses=losses, answer_changes=changed,
                net_pp=100*(wins-losses)/n,
                ci95_pp=[draws[int(.025*bootstrap)],draws[int(.975*bootstrap)-1]],
                output_saving_pct=100*(1-sa["tokens"]/sb["tokens"]) if sb["tokens"] else None,
                family_net={f:sum(ds) for f,ds in sorted(by_family.items())})

def calibrate(rows):
    """Fit threshold on archived V28 fresh only. No held-out labels used."""
    train=[r for r in rows if r["split"]=="fresh"]
    out={}
    for style in STYLES:
        fixed=metrics(train,"fixed3",0,style)
        f=summary(fixed)
        grid=[]
        for threshold in GRID:
            a=metrics(train,"adaptive",threshold,style)
            s=summary(a)
            net=s["correct"]-f["correct"]
            family_delta={k:s["by_family"][k]-v for k,v in f["by_family"].items()}
            eligible=100*net/f["n"] >= -MARGIN_PP and min(family_delta.values())>=-2
            grid.append(dict(threshold=threshold,eligible=eligible,net=net,
                             savings_pct=100*(1-s["tokens"]/f["tokens"]),
                             second_skipped=s["second_skipped"],family_delta=family_delta))
        # Monotone token savings; use lower threshold for a tie.
        chosen=max((x for x in grid if x["eligible"]),key=lambda x:(x["savings_pct"],-x["threshold"]))
        out[style]=dict(threshold=chosen["threshold"],grid=grid)
    return out

def prepare(archive_path,out,per_family=40):
    rows=archive(archive_path)
    assert len(rows)==440 and sum(x["split"]=="fresh" for x in rows)==240
    cal=calibrate(rows)
    # Independent seed; also check normalized identities against archived evaluation + dev.
    panel=fresh(SEED,per_family)
    old={x["id"] for x in rows} | {x["id"] for x in fresh(DEV_SEED)}
    assert not old.intersection(x["id"] for x in panel)
    out.mkdir(parents=True,exist_ok=False)
    save(out/"questions.json",[{k:x[k] for k in ("id","question","form","family")} for x in panel])
    save(out/"key.json",{x["id"]:normalize(x["answer"],x["form"]) for x in panel})
    save(out/"registration.json",dict(seed=SEED,per_family=per_family,n=len(panel),
         original_commit="0283737917ec43dfd3d21079dfe4af0bdb2cf498",
         archive_sha256=hashlib.sha256(archive_path.read_bytes()).hexdigest(),
         calibration=cal, old_exact_overlap=0, policies=list(POLICIES),
         primary="adaptive vs fixed3, structured prompt; pointwise paired stratified 95% CI",
         gate="lower bound > -2 pp and >=10% output token savings; exploratory other arms",
         questions_sha256=hashlib.sha256((out/"questions.json").read_bytes()).hexdigest(),
         key_sha256=hashlib.sha256((out/"key.json").read_bytes()).hexdigest()))
    # Historical replay is descriptive, and adaptive/fresh is in-sample calibration.
    hist={}
    for split in ("fresh","bbh"):
        subset=[r for r in rows if r["split"]==split]
        for style in STYLES:
            fixed=metrics(subset,"fixed3",0,style)
            threshold=cal[style]["threshold"]
            hist[split+"_"+style]={p:{**summary(a:=metrics(subset,p,threshold,style)),
                    **comparison(a,fixed,bootstrap=2000)} for p in POLICIES}
    save(out/"historical_replay.json",hist)
    print(json.dumps({"registration":out.name,"thresholds":{s:cal[s]["threshold"] for s in STYLES},
                      "historical":{k:{p:{z:v[z] for z in ("correct","tokens","second_skipped","output_saving_pct")}
                      for p,v in x.items()} for k,x in hist.items()}},indent=2))

def score(run, outputs, report):
    reg=read(run/"registration.json")
    qr=run/"questions.json"
    kr=run/"key.json"
    assert hashlib.sha256(qr.read_bytes()).hexdigest()==reg["questions_sha256"]
    assert hashlib.sha256(kr.read_bytes()).hexdigest()==reg["key_sha256"]
    questions=read(qr); keys=read(kr)
    families={r["id"]:r["family"] for r in questions}
    forms={r["id"]:r["form"] for r in questions}
    result={}
    for style in STYLES:
        traces={}
        for policy in POLICIES:
            f=outputs/style/policy/"completed.json"
            if not f.exists():
                continue
            receipt=read(f); records={}
            assert receipt["registration_sha256"]==hashlib.sha256((run/"registration.json").read_bytes()).hexdigest()
            assert receipt["style"]==style and receipt["policy"]==policy
            for batch in receipt["batches"]:
                data=read(f.parent/batch)
                for r in data["rows"]:
                    ident=r["id"]; draws=r["attempts"]
                    assert ident not in records and ident in keys
                    for d in draws:
                        assert d==record(d["text"],forms[ident],d["finish"],d["tokens"],d["prompts"])
                        assert 0<d["tokens"]<=2048 and d["finish"] in ("stop","length")
                    a=decision(policy,draws,reg["calibration"][style]["threshold"])
                    assert a==r["answer"]
                    records[ident]=dict(family=families[ident],answer=a,correct=a==keys[ident],
                          attempts=len(draws),tokens=sum(x["tokens"] for x in draws),
                          input_tokens=sum(x["prompts"] for x in draws))
            assert records.keys()==keys.keys()
            assert receipt["metrics"]["generated_tokens"]==sum(r["tokens"] for r in records.values())
            assert receipt["metrics"]["input_tokens"]==sum(r["input_tokens"] for r in records.values())
            traces[policy]=records
            result[style+"/"+policy]={**summary(records),"live":receipt["metrics"]}
        if "fixed3" in traces:
            for p,a in traces.items():
                result[style+"/"+p].update(comparison(a,traces["fixed3"]))
            # Shared-draw counterfactual replay on exactly the fixed live outputs.
            fixedrows=[]
            for batch in read(outputs/style/"fixed3"/"completed.json")["batches"]:
                for r in read(outputs/style/"fixed3"/batch)["rows"]:
                    k=r["id"]; draws=r["attempts"]
                    fixedrows.append(dict(id=k,family=families[k],gold=keys[k],
                        results={**{style+str(i):d for i,d in enumerate(draws)},
                                 style+"_vote":{"answer":vote([d["answer"] for d in draws])}}))
            base=metrics(fixedrows,"fixed3",0,style)
            for p in POLICIES:
                a=metrics(fixedrows,p,reg["calibration"][style]["threshold"],style)
                result[style+"/"+p+"_shared_draw_replay"]={**summary(a),**comparison(a,base)}
    # Promotion requires held-out accuracy non-inferiority AND measured savings; never deploy.
    primary=result.get("structured/adaptive")
    result["primary_gate_passed"]=bool(primary and primary.get("ci95_pp",[float("-inf")])[0]>-MARGIN_PP
                          and primary.get("output_saving_pct",0)>=MIN_SAVING)
    save(report,result)
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    sub=ap.add_subparsers(dest="cmd",required=True)
    p=sub.add_parser("prepare"); p.add_argument("--archive",type=Path,default=BASE/"run/scored.json")
    p.add_argument("--out",type=Path,required=True); p.add_argument("--per-family",type=int,default=40)
    p=sub.add_parser("score"); p.add_argument("--run",type=Path,required=True)
    p.add_argument("--outputs",type=Path,required=True); p.add_argument("--report",type=Path,required=True)
    a=ap.parse_args()
    if a.cmd=="prepare": prepare(a.archive,a.out,a.per_family)
    else: score(a.run,a.outputs,a.report)
