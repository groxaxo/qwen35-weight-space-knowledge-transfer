"""Run once before any V28 evaluation. Never overwrite an existing registration."""
import datetime, random, subprocess
from design import *
import tasks, grade

def provenance():
    meta = {a: read(V23/f"{a}.json") for a in TARGETED}
    t = read(V23/"teacher_targets.json")
    teacher = read(V23/"teacher_scan.json")
    bridge = read(V23/"student_bridge.json")
    check(sha(V23/"teacher_targets.npz")==t["sha256"])
    check(sha(V23/"teacher_traces.json")==t["trace_sha256"])
    inputs = meta["aligned"]["inputs"]
    digests = {k:sha(p) for k,p in model_paths().items()}
    for a,m in meta.items():
        x=m["inputs"]
        check(digests[a]==m["sha256"] and digests["parent"]==x["parent_sha256"]==m["parent_sha256"])
        check(x["groups"]==m["groups"]==inputs["groups"])
        check(x["arm"]==a and x["aux"]==(0. if a=="traces" else .65))
        check(x["examples"]==t["accepted"]==235)
        check(x["bridge_sha256"]==sha(V23/"student_bridge.json"))
        check(x["teacher_scan_qualified"]==teacher["qualified"]==bridge["teacher_qualified"])
        check(x["student_bridge_qualified"]==bridge["student_qualified"])
        for k,v in x.items():
            if k not in ("aux","arm","donors_sha256"):
                check(v==inputs[k],k)
        if a!="traces":
            check(x["donors_sha256"]==sha(V23/"teacher_targets.json"))
    return dict(adapters=digests, training={k:v["inputs"] for k,v in meta.items()},
                gates=dict(teacher=teacher["qualified"],student=bridge["student_qualified"]),
                teacher_source={k:t[k] for k in ("trace_sha256","sha256","attempted","accepted")})

def prepare():
    check(not (RUN/"protocol.json").exists() and not (RUN/"raw").exists(),"already frozen")
    meta=provenance()
    bbh=ROOT/"bbh_source"
    check(subprocess.check_output(["git","rev-parse","HEAD"],cwd=bbh,text=True).strip()==tasks.PUBLIC_REV)
    check(not subprocess.check_output(["git","status","--porcelain"],cwd=bbh))
    cases=tasks.fresh()+tasks.public(bbh)
    ids={r["id"] for r in cases}
    check(len(ids)==440)
    past=set()
    paths=[V23/"teacher_traces.json",*(PREV/"v27/run").glob("*.key.json")]
    paths.extend(PREV/"math_transfer/data"/(a+".json") for a in ("math_train","math_development","math500","fresh240"))
    for p in paths:
        for row in read(p):
            past.add(tasks.fingerprint(row.get("problem",row.get("prompt"))))
    check(not ids.intersection(past),"historical question collision")
    check(not ids.intersection(r["id"] for r in tasks.fresh(28121603,2)),"dev collision")
    check(all(grade.normalize(r["answer"],r["form"]) is not None for r in cases),"unsupported answer form")
    # Each GPU handles the same number per family, each case stays on one GPU for every comparison.
    counts={}
    questions=[]
    keys=[]
    for c in cases:
        family=c["family"]
        k=counts.get(family,0)
        counts[family]=k+1
        questions.append(dict(id=c["id"],form=c["form"],question=c["question"],shard=k%2))
        keys.append({k:v for k,v in c.items() if k!="question"})
    random.Random(28121605).shuffle(questions)
    save(RUN/"questions.json",questions)
    save(RUN/"key.json",keys)
    model=read(PREV/"v27/run/protocol.json")["design"]["model_files"]
    for path in MODEL.iterdir():
        if path.is_file() and path.name not in model:
            model[path.name]=sha(path)
    files=["run/questions.json","run/key.json","tasks.py","grade.py","design.py","generate.py",
           "reference/math_student_worker.py","prepare.py","reference/BBH-LICENSE"]
    protocol=dict(registered_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  decisions=DECISIONS,arms=ARMS,engine=SETTINGS,token_cap=LIMIT,counts=counts,
                  historical_unique=len(past), overlap=0, bbh_revision=tasks.PUBLIC_REV,
                  revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",model=model,
                  files={p:sha(ROOT/p) for p in files},**meta)
    verify(protocol)
    save(RUN/"protocol.json",protocol)
    print("Frozen",protocol["registered_utc"],sha(RUN/"protocol.json"),len(past),counts,protocol["gates"])

if __name__=="__main__":
    prepare()
