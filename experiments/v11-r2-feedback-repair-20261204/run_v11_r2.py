"""V11-r2: visible-feedback repair diagnostic and gated activation transfer."""
from pilot_common import *
import feedback_tools as fb
import parent_run_v11 as mech
from contextlib import nullcontext
REUSED_BASELINES = []

def task(row):
    r = dict(row)
    if "spec" not in r:
        marker = "\n\nRequired interface:\n"
        assert marker in r["prompt"], r["id"]
        r["spec"] = r["prompt"].split("\n\n", 1)[1].split(marker, 1)[0]
    assert len(r["tests"]) == 10
    return r

def assess_many(rows, outputs, hidden=False):
    assert len(rows)==len(outputs), "Prediction count mismatch"
    assert len({r["id"] for r in rows})==len(rows), "Duplicate task IDs"
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        return list(ex.map(lambda x: fb.assess_candidate(x[0], x[1], BOX, checked, include_hidden=hidden), zip(rows, outputs)))

def make_prompt(row, mode="feedback"):
    if mode == "resynthesis":
        return fb.regeneration_prompt(row, row["feedback"])
    return fb.repair_prompt(row, row["candidate"], row["feedback"] if mode == "feedback" else None)

def stats(preds, rows):
    return {
        "n": len(preds),
        "initial_parse_or_policy_n":sum(r.get("initial_error_stage")=="parse_or_policy" for r in rows),
        "initial_runtime_n":sum(r.get("initial_error_stage")!="parse_or_policy" for r in rows),
        "repaired_initial_parse_or_policy":sum(x["passed"] is True and r.get("initial_error_stage")=="parse_or_policy" for x,r in zip(preds,rows)),
        "repaired_initial_runtime":sum(x["passed"] is True and r.get("initial_error_stage")!="parse_or_policy" for x,r in zip(preds,rows)),
        "passed": sum(x["passed"] is True for x in preds),
        "visible_passed": sum(x["visible_passed"] is True for x in preds),
        "hidden_passed": sum(x["hidden_passed"] is True for x in preds),
        "parse_or_policy_failures": sum(x.get("error_stage") == "parse_or_policy" for x in preds),
        "infrastructure_failures": sum(bool(x.get("infrastructure_failure")) or x.get("error_stage") == "infrastructure" for x in preds),
        "unchanged_candidates": sum((x.get("code") or x["raw"]).strip() == r["candidate"].strip() for x, r in zip(preds, rows)),
    }

def evaluate_repair(m, t, rows, name, mode="feedback"):
    started = time.monotonic()
    prompts = [make_prompt(r, mode) for r in rows]
    cached_path=RUN/(name+".json")
    cache=None
    if name in P.get("resume_baseline_names",[]) and cached_path.exists():
        cache=read_json(cached_path)
        assert cache["complete"] and cache["n"]==len(rows)
        assert cache["prompts"]==prompts, "Cached inference prompts changed"
        assert [x["id"] for x in cache["predictions"]]==[r["id"] for r in rows]
        cache_hash=digest(cached_path)
        raw=[x["raw"] for x in cache["predictions"]]
        REUSED_BASELINES.append({"arm":name,"source_sha256":cache_hash,"n":len(raw),
                                 "raw_sha256":hashlib.sha256(json.dumps(raw,ensure_ascii=False).encode()).hexdigest()})
        put("baseline_recovery.json",REUSED_BASELINES)
    else:
        raw = generate(m, t, prompts) if rows else []
    # Hidden tests are used only for scoring a complete, already generated arm.
    preds = assess_many(rows, raw, hidden=True)
    result = dict(complete=True, **stats(preds, rows), predictions=preds,
                  prompts=prompts, seconds=round(time.monotonic()-started, 2))
    if cache is not None:
        result.update(generation_reused=True,cached_source_sha256=cache_hash,
                      prior_evaluation_seconds=cache["seconds"],regrade_seconds=result["seconds"])
    put(name+".json", result)
    assert result["infrastructure_failures"]==0, "Infrastructure failure in "+name+"; see stored receipts"
    say(stage="repair_evaluation", arm=name, **stats(preds, rows))
    return result

def paired(a, b):
    p = {x["id"]: x["passed"] is True for x in a["predictions"]}
    q = {x["id"]: x["passed"] is True for x in b["predictions"]}
    assert len(p)==len(a["predictions"]) and len(q)==len(b["predictions"]), "Duplicate predictions"
    assert set(p) == set(q)
    d = np.array([int(q[k])-int(p[k]) for k in p])
    if not len(d):
        return {"n":0,"recovered":0,"regressed":0,"delta":0,"ci95":[None,None]}
    return dict(n=len(d), recovered=int((d>0).sum()), regressed=int((d<0).sum()),
                delta=int(d.sum()), ci95=mech.cluster_ci(d)["ci95"])

def normalize_reference(source):
    # Syntax-only transformation: never execute generated source on this host.
    class StripDocstrings(ast.NodeTransformer):
        def clean(self,node):
            self.generic_visit(node)
            if node.body and isinstance(node.body[0],ast.Expr) and isinstance(node.body[0].value,ast.Constant) and isinstance(node.body[0].value.value,str):
                node.body.pop(0)
                if not node.body and not isinstance(node,ast.Module):node.body=[ast.Pass()]
            return node
        visit_Module=clean
        visit_FunctionDef=clean
        visit_AsyncFunctionDef=clean
        visit_ClassDef=clean
    tree=StripDocstrings().visit(ast.parse(source))
    return ast.unparse(ast.fix_missing_locations(tree))+"\n"

def prepare():
    if P.get("resume_baseline_names") and (RUN/"preparation.json").exists():
        info=read_json(RUN/"preparation.json")
        assert digest(RUN/"frozen_dev_cohort.json")==info["cohort_sha256"]
        assert digest(RUN/"frozen_calibration.json")==info["calibration_sha256"]
        assert info["excluded_task_ids"]==P["excluded_task_ids"]
        for part in ("fit","causal_holdout","validation"):split(part)
        assert digest(R/"parent_dev_initial.json")==info["parent_initial_sha256"]
        cal=read_json(RUN/"frozen_calibration.json");cohort=read_json(RUN/"frozen_dev_cohort.json")
        say(stage="resumed_frozen_data",eligible=len(cohort),fit=info["fit"],causal_holdout=info["causal_holdout"])
        return cal,cohort,info
    parent = read_json(R/"parent_dev_initial.json")
    byid = {x["id"]:x for x in parent["predictions"]}
    all_dev = [task(r) for r in split("validation")]
    assert set(byid) == {r["id"] for r in all_dev}
    excluded=P["excluded_task_ids"]
    assert set(excluded).issubset(byid)
    dev=[r for r in all_dev if r["id"] not in excluded]
    put("excluded_tasks.json",excluded)
    initial = assess_many(dev, [byid[r["id"]]["raw"] for r in dev])
    put("initial_visible.json", initial)
    cohort = []
    for r, a in zip(dev, initial):
        if a["eligible_for_repair"]:
            candidate = a["code"] or a["raw"]
            cohort.append(dict(r, candidate=candidate, feedback=fb.render_feedback(r,a),
                               initial_error_stage=a["error_stage"]))
    # Recheck positive controls and initial visible failures on calibration only.
    fit = [dict(task(r), fit=True) for r in split("fit")]
    hold = [dict(task(r), fit=False) for r in split("causal_holdout")]
    allcal = fit+hold
    for r in allcal:
        r["reference_original_sha256"]=hashlib.sha256(r["good"].encode()).hexdigest()
        r["good"]=normalize_reference(r["good"])
    bad = assess_many(allcal, [r["bad"] for r in allcal])
    good = assess_many(allcal, [r["good"] for r in allcal], hidden=True)
    records = []; cal = []
    for r, a, g in zip(allcal, bad, good):
        usable = bool(a["eligible_for_repair"] and g["passed"])
        records.append({"id":r["id"],"fit":r["fit"],"bad":a,"good":g,"included":usable})
        if usable:
            cal.append(dict(r, candidate=a["code"] or a["raw"], feedback=fb.render_feedback(r,a)))
    assert not ({r["id"] for r in cal} & {r["id"] for r in cohort})
    put("calibration_receipts.json", records)
    assert not any(x.get("infrastructure_failure") for x in initial+bad+good), "Infrastructure failures during preparation"
    put("frozen_calibration.json", cal)
    put("frozen_dev_cohort.json", cohort)
    info = {
        "source_dev_n":len(all_dev), "compatible_dev_n":len(dev), "excluded_task_ids":excluded, "eligible":len(cohort),
        "parse_or_policy_initial":sum(r["initial_error_stage"]=="parse_or_policy" for r in cohort),
        "visible_only_eligibility":True, "visible":3, "hidden":7,
        "fit":sum(r["fit"] for r in cal), "causal_holdout":sum(not r["fit"] for r in cal),
        "parent_initial_sha256":digest(R/"parent_dev_initial.json"),
        "cohort_sha256":digest(RUN/"frozen_dev_cohort.json"),
        "calibration_sha256":digest(RUN/"frozen_calibration.json"),
        "calibration_positive_controls":sum(bool(g["passed"]) for g in good),
        "calibration_positive_control_total":len(good),
        "reference_normalization":"AST removes docstrings/comments; revalidated on all 10 tests",
        "sealed_test_opened":False
    }
    put("preparation.json", info)
    say(stage="prepared", **info)
    return cal, cohort, info

def calibrated_seq(m, t, row, feedback):
    q = old.chat(t, make_prompt(row, "feedback" if feedback else "no_feedback"))
    a = t.encode(code_text(row["good"]), add_special_tokens=False)+[old.eos_id(m,t)]
    assert len(a) <= P["max_answer_tokens"]+1, row["id"]
    pos = np.unique(np.linspace(len(q)-1,len(q)+len(a)-2,min(12,len(a)),dtype=int))
    return q+a, len(q), pos

def causal_ce(m,t,row,l,k,v=None,dose=1):
    # Test an added direction on the SAME feedback-conditioned inference task.
    ids,start,pos=calibrated_seq(m,t,row,True)
    x=torch.tensor([ids],device="cuda"); ix=torch.tensor(pos,device="cuda")
    with torch.inference_mode(),mech.inject(m,l,k,v,dose,start-1):
        z=m(input_ids=x,use_cache=False,logits_to_keep=ix).logits[0].float()
        return float(F.cross_entropy(z,x[0,ix+1]))

mech.make_seq = calibrated_seq
mech.ce_task = causal_ce

def small(res):
    return {k:v for k,v in res.items() if k not in ("predictions","prompts")}

def preservation_loss(base, out):
    b={r["id"]:r["correct"] for r in base["predictions"]}
    a={r["id"]:r["correct"] for r in out["predictions"]}
    assert set(a)==set(b)
    return [k for k in b if b[k] and not a[k]]

def write_summary(report):
    b=report.get("baselines",{})
    lines=["# V11-r2 feedback repair rerun", "",
           "One RTX 3090 on host 12700; existing environment and source models reused.",
           "", "## Repair setup", "",
           "- First 3 tests visible; remaining 7 withheld from all generation prompts.",
           "- Feedback placed before the candidate; concise code and 512-token generation budget in every arm.",
           "- Syntax and policy failures retained; cohort selected only by visible failures.",
           "- Same faulty candidate in calibration feedback/no-feedback contexts; correct answer occurs only as a teacher-forced training target.",
           "- All development tasks were exposed in prior experiments. This is a diagnostic, not an independent benchmark.",
           "", "## Measured baseline controls", "",
           "| Arm | All tests passed | Visible tests passed | Hidden tests passed | Unchanged candidate |",
           "|---|---:|---:|---:|---:|"]
    for name,r in b.items():
        lines.append(f"| {name} | {r['passed']}/{r['n']} | {r['visible_passed']}/{r['n']} | {r['hidden_passed']}/{r['n']} | {r['unchanged_candidates']}/{r['n']} |")
    lines+=["", "## Transfer decision", "", report.get("verdict","Run incomplete."),""]
    if report.get("interventions"):
        lines+=["| Intervention | All tests passed | Recovered / regressed vs feedback baseline | V5 preservation |",
                "|---|---:|---:|---:|"]
        for name,a in report["interventions"].items():
            lines.append(f"| {name} | {a['passed']}/{a['n']} | {a['paired']['recovered']} / {a['paired']['regressed']} | {a['preservation']}/60 |")
    lines+=["", "## Evidence", "",
            "- runs/FINAL_REPORT.json: complete machine-readable results and gate decisions.",
            "- runs/*feedback.json, runs/intervention_*.json: exact generated code, prompts and visible/hidden execution receipts.",
            "- runs/calibration_receipts.json: verified calibration positives and failed visible candidates.",
            "- protocol.json: frozen protocol used for this rerun.",
            "", "## Limits", "",
            "A successful prompting diagnostic is not evidence of weight-space transfer. Activation transfer requires gains over the no-activation, native, random and shuffled controls, preservation and causal gates. The original V11 sealed test stays unopened. Original model file hashes are verified before and after the run.",
            ""]
    (R/"RESULTS.md").write_text("\n".join(lines))

def main():
    seed(); started=time.monotonic(); before=integrity()
    codefiles=["run_v11_r2.py","feedback_tools.py","pilot_common.py","parent_run_v11.py","sandbox.py"]
    put("run_info.json", {"gpu":torch.cuda.get_device_name(0),"visible_devices":os.environ.get("CUDA_VISIBLE_DEVICES"),
         "protocol_sha256":digest(R/"protocol.json"),"source_sha256":{n:digest(R/n) for n in codefiles},"model_hashes":before,
         "torch":torch.__version__,"started_unix":time.time(),"resumption":P.get("resumption")})
    cal,cohort,prep=prepare()
    assert len(cohort)>=6 and prep["fit"]>=8 and prep["causal_holdout"]>=5, "Insufficient valid calibration or repair cases"
    baselines={}
    m,t=load("student08b")
    baselines["original_feedback"]=evaluate_repair(m,t,cohort,"original_feedback")
    apply_v5(m)
    for name,mode in [("v5_no_feedback","no_feedback"),("v5_feedback","feedback"),("v5_resynthesis_feedback","resynthesis")]:
        baselines[name]=evaluate_repair(m,t,cohort,name,mode)
    basepres=preserve(m,t,"validation","v5_pres")
    sd,sr=mech.capture(m,t,cal,"student")
    del m,t; clear()

    m,t=load("teacher4b")
    from transformers import AutoTokenizer
    st=AutoTokenizer.from_pretrained(V/"models/student08b",local_files_only=True,trust_remote_code=False)
    assert st.get_vocab()==t.get_vocab()
    for row in cal+cohort:
        for mode in ("feedback","no_feedback"):
            assert old.chat(st,make_prompt(row,mode))==old.chat(t,make_prompt(row,mode))
    del st
    baselines["teacher_feedback"]=evaluate_repair(m,t,cohort,"teacher_feedback")
    put("baseline_summary.json",{n:small(r) for n,r in baselines.items()})
    td,tr=mech.capture(m,t,cal,"teacher"); assert sr==tr
    gate=mech.teacher_probe(m,t,cal,td,tr)
    gate["scope"]="Same faulty code and same target, with/without visible feedback; selected direction added to feedback-conditioned heldout tasks."
    c=gate["selected"]; l,s,k,dose=c["teacher_layer"],c["student_layer"],c["kind"],c["dose"]
    donor=load_npz(RUN/"teacher_direction.npz")
    hold=[r for r in cal if not r["fit"]]
    exec_base=evaluate_repair(m,t,hold,"teacher_heldout_base")
    with mech.inject(m,l,k,donor["direction"],dose):
        exec_target=evaluate_repair(m,t,hold,"teacher_heldout_intervention")
    with mech.inject(m,l,k,donor["random"],dose):
        exec_random=evaluate_repair(m,t,hold,"teacher_heldout_random")
    rep=generate(m,t,[make_prompt(r) for r in hold[:P["batch_size"]]])
    exact=sum(a==b["raw"] for a,b in zip(rep,exec_base["predictions"]))
    gate["executable"]={"base":small(exec_base),"target":small(exec_target),"random":small(exec_random),
        "paired":paired(exec_base,exec_target),"rescue_exact":exact,"rescue_n":len(rep)}
    gate["executable_gate"]=bool(exec_target["passed"]>max(exec_base["passed"],exec_random["passed"]) and exact==len(rep))
    put("teacher_gate.json",gate)
    say(stage="teacher_executable_gate",passed=gate["executable_gate"],base=exec_base["passed"],
        target=exec_target["passed"],random=exec_random["passed"])
    del m,t;clear()

    flags=np.array([r["fit"] for r in tr for _ in range(r["positions"])])
    teacher=td[f"{l}_{k}"];student=sd[f"{s}_{k}"]
    v,alignment=mech.learn_map(teacher,student,flags,donor["direction"])
    rng=np.random.default_rng(P["seed"])
    shuffled_student=student.copy()
    shuffled_student[flags]=student[flags][rng.permutation(int(flags.sum()))]
    shuffled,shuffled_alignment=mech.learn_map(teacher,shuffled_student,flags,donor["direction"])
    n=float(np.linalg.norm(v))
    native=mech.normal(student[flags].mean(0),n)
    random_vec=mech.normal(rng.normal(size=v.shape).astype(np.float32),n)
    shuffled=mech.normal(shuffled,n)
    vectors={"functional":v,"native":native,"random":random_vec,"shuffled":shuffled}
    atomic_npz(RUN/"student_directions.npz",**vectors)
    put("alignment_report.json",dict(functional=alignment,shuffled=shuffled_alignment))
    say(stage="alignment",**alignment)

    m,t=load("student08b");apply_v5(m)
    arms={};full={}
    base=baselines["v5_feedback"]
    for name,vec in vectors.items():
        with mech.inject(m,s,k,vec,dose):
            out=evaluate_repair(m,t,cohort,"intervention_"+name)
            pr=preserve(m,t,"validation",name+"_pres")
        with mech.inject(m,s,k,vec,dose,start=0):
            pp=old.perplexity(m,t,V/"source_v3/data/generic_validation.jsonl")
        pr.update(ppl=pp["ppl"],ppl_tokens=pp["tokens"],ppl_policy="all positions streaming proxy")
        put(name+"_pres.json",pr)
        full[name]=out
        arms[name]=dict(small(out),paired=paired(base,out),preservation=pr["correct"],
                        lost=preservation_loss(basepres,pr),ppl=pr["ppl"])
        put("student_interventions.json",dict(base=small(base),base_preservation=basepres["correct"],
                                             base_ppl=basepres["ppl"],arms=arms))
        say(stage="student_gate_metrics",arm=name,**arms[name])
    replay=generate(m,t,[make_prompt(r) for r in cohort[:P["batch_size"]]])
    rescue=sum(a==b["raw"] for a,b in zip(replay,base["predictions"]))
    f=arms["functional"]
    gates={
        "teacher_prefix":bool(gate["prefix_gate"]),
        "teacher_executable":bool(gate["executable_gate"]),
        "alignment_better_than_zero":alignment["relative_error"]<1,
        "student_plus_two":f["passed"]>=base["passed"]+2,
        "student_above_controls":f["passed"]>max(arms[x]["passed"] for x in ("native","random","shuffled")),
        "student_paired_ci_positive":f["paired"]["ci95"][0]>0,
        "preservation_no_losses":not f["lost"],
        "perplexity_bound":f["ppl"]<=basepres["ppl"]*1.05,
        "exact_rescue":rescue==len(replay),
        "no_infrastructure_failures":all(r["infrastructure_failures"]==0 for r in list(baselines.values())+list(full.values()))
    }
    qualified=all(gates.values())
    put("selection.json",dict(gates=gates,intervention_qualified=qualified,rescue_exact=rescue,rescue_n=len(replay)))
    write=None
    if qualified:
        fit=[r for r in cal if r["fit"]]
        previous=mech.make_seq
        mech.make_seq=lambda model,tok,row,feedback: calibrated_seq(model,tok,row,True)
        try:
            target,orig,wr=mech.fit_write(m,t,fit,s,k,v*dose)
        finally:
            mech.make_seq=previous
        try:
            out=evaluate_repair(m,t,cohort,"written_dev")
            pr=preserve(m,t,"validation","written_pres")
            losses=preservation_loss(basepres,pr);comparison=paired(base,out)
            write=dict(wr,passed=out["passed"],n=len(cohort),paired=comparison,preservation=pr["correct"],
                       lost=losses,ppl=pr["ppl"],qualified=bool(out["passed"]>=base["passed"]+2 and
                       out["passed"]>max(arms[x]["passed"] for x in ("native","random","shuffled")) and
                       comparison["ci95"][0]>0 and not losses and pr["ppl"]<=basepres["ppl"]*1.05))
            put("write_gate.json",write)
        finally:
            with torch.no_grad():target.weight.copy_(orig)
    del m,t;clear()
    assert integrity()==before
    if not qualified:
        verdict="Activation transfer rejected: "+", ".join(k for k,vv in gates.items() if not vv)+". No weight patch was written or promoted."
    elif not write["qualified"]:
        verdict="Activation intervention passed the development gates, but the bounded weight write failed validation. No model promoted."
    else:
        verdict="Development intervention and bounded write passed. No promotion: independent confirmation on untouched tasks is still required."
    report={
        "complete":True,"version":P["version"],"preparation":prep,
        "baseline_recovery":REUSED_BASELINES,"resumption":P.get("resumption"),
        "baselines":{n:small(r) for n,r in baselines.items()},
        "feedback_vs_no_feedback":paired(baselines["v5_no_feedback"],base),
        "resynthesis_vs_feedback":paired(base,baselines["v5_resynthesis_feedback"]),
        "v5_vs_original_feedback":paired(baselines["original_feedback"],base),
        "teacher":gate,"alignment":alignment,"shuffled_alignment":shuffled_alignment,
        "base_preservation":small(basepres),"interventions":arms,"gates":gates,
        "intervention_qualified":qualified,"write":write,"promote":False,
        "sealed_test_opened":False,"model_hashes_unchanged":True,
        "runtime_s":round(time.monotonic()-started,2),"verdict":verdict,
        "scope":"Exposed development diagnostic; fixed visible/hidden assertion split does not establish semantic independence. Original models unchanged; no official benchmark or individual neuron claim."
    }
    put("FINAL_REPORT.json",report);write_summary(report)
    say(stage="FINAL",verdict=verdict,baselines=report["baselines"],gates=gates,runtime_s=report["runtime_s"])

if __name__=="__main__":
    main()
