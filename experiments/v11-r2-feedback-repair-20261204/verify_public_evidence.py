"""Verify numerical summaries and exact interrupted-run recovery; no GPU/models."""
from pathlib import Path
import hashlib
import json
import numpy as np

R=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def raw_sha(raw):return hashlib.sha256(json.dumps(raw,ensure_ascii=False).encode()).hexdigest()

def count(preds,cohort):
    byid={r["id"]:r for r in cohort}
    assert len(byid)==len(cohort)
    assert len({p["id"] for p in preds})==len(preds)
    assert {p["id"] for p in preds}==set(byid)
    n=0;visible=0;hidden=0;unchanged=0;parse=0;infra=0;repaired_parse=0;repaired_runtime=0
    for p in preds:
        assert p["fully_graded"] is True
        assert bool(p["passed"]) == (bool(p["visible_passed"]) and bool(p["hidden_passed"]))
        n+=bool(p["passed"]);visible+=bool(p["visible_passed"]);hidden+=bool(p["hidden_passed"])
        parse+=p.get("error_stage")=="parse_or_policy"
        infra+=bool(p.get("infrastructure_failure")) or p.get("error_stage")=="infrastructure"
        row=byid[p["id"]]
        unchanged+=(p.get("code") or p["raw"]).strip()==row["candidate"].strip()
        repaired_parse+=bool(p["passed"]) and row.get("initial_error_stage")=="parse_or_policy"
        repaired_runtime+=bool(p["passed"]) and row.get("initial_error_stage")!="parse_or_policy"
        for field,size in [("visible_receipt",3),("hidden_receipt",7)]:
            receipt=p.get(field)
            if receipt and receipt.get("results"):
                assert len(receipt["results"])==size,(p["id"],field)
            if receipt and receipt.get("resource_failure")=="memory":
                assert receipt["container_state"]["OOMKilled"] is True
                assert receipt["limits"]["memory_bytes"]==536870912
    return dict(n=len(preds),passed=n,visible_passed=visible,hidden_passed=hidden,
                unchanged_candidates=unchanged,parse_or_policy_failures=parse,infrastructure_failures=infra,
                initial_parse_or_policy_n=sum(r.get("initial_error_stage")=="parse_or_policy" for r in cohort),
                initial_runtime_n=sum(r.get("initial_error_stage")!="parse_or_policy" for r in cohort),
                repaired_initial_parse_or_policy=repaired_parse,repaired_initial_runtime=repaired_runtime)

def compare(a,b):
    p={r["id"]:bool(r["passed"]) for r in a}
    q={r["id"]:bool(r["passed"]) for r in b}
    assert len(p)==len(a) and len(q)==len(b) and set(p)==set(q)
    d=[int(q[k])-int(p[k]) for k in p]
    return dict(n=len(d),recovered=sum(x>0 for x in d),regressed=sum(x<0 for x in d),delta=sum(d))

def check_counts(record, expected):
    for k,v in expected.items():assert record[k]==v,(k,record[k],v)

def verify_recovery(report,protocol):
    records=read(R/"runs/baseline_recovery.json")
    assert records==report["baseline_recovery"]
    expected=protocol["resume_baseline_names"]
    assert len({r["arm"] for r in records})==len(records)==len(expected)
    assert {r["arm"] for r in records}==set(expected)
    attempt=R/"attempts/attempt2-resource-classification"
    assert sha(attempt/"runs/frozen_dev_cohort.json")==sha(R/"runs/frozen_dev_cohort.json")
    total=0
    for rec in records:
        name=rec["arm"]
        before_path=attempt/"runs"/(name+".json")
        before=read(before_path);after=read(R/"runs"/(name+".json"))
        assert sha(before_path)==rec["source_sha256"]==after["cached_source_sha256"],name
        assert before["prompts"]==after["prompts"],name
        assert [p["id"] for p in before["predictions"]]==[p["id"] for p in after["predictions"]],name
        old_raw=[p["raw"] for p in before["predictions"]]
        new_raw=[p["raw"] for p in after["predictions"]]
        assert old_raw==new_raw and len(old_raw)==rec["n"],name
        assert raw_sha(old_raw)==rec["raw_sha256"],name
        assert after["generation_reused"] is True,name
        total+=len(old_raw)
    proof_path=R/"runs/resource_limit_regrade_verified.json"
    proof=read(proof_path)
    provenance=read(R/"RECOVERY_PROVENANCE.json")
    assert sha(proof_path)==provenance["resource_regrade_proof"]["sha256"]
    prior_path=attempt/"runs/v5_resynthesis_feedback.json"
    assert sha(prior_path)==proof["source_file_sha256"]
    prior=next(p for p in read(prior_path)["predictions"] if p["id"]==proof["task_id"])
    assert hashlib.sha256(prior["raw"].encode()).hexdigest()==proof["saved_generation_sha256"]
    assert prior["raw"]==proof["assessment"]["raw"]
    assert proof["assessment"]["passed"] is False
    assert proof["assessment"]["infrastructure_failure"] is False
    for name in ("visible_receipt","hidden_receipt"):
        receipt=proof["assessment"][name]
        assert receipt["resource_failure"]=="memory" and receipt["container_state"]["OOMKilled"] is True
        assert receipt["limits"]["memory_bytes"]==536870912
        assert proof["containers_removed"][name] is True
    final=next(p for p in read(R/"runs/v5_resynthesis_feedback.json")["predictions"] if p["id"]==proof["task_id"])
    assert final["raw"]==prior["raw"] and final["passed"] is False
    assert final["infrastructure_failure"] is False
    return total

def verify_preservation(report):
    base=read(R/"runs/v5_pres.json")
    b={r["id"]:bool(r["correct"]) for r in base["predictions"]}
    assert len(b)==base["total"] and sum(b.values())==base["correct"]
    assert report["base_preservation"]["correct"]==base["correct"]
    for name,arm in report["interventions"].items():
        pr=read(R/"runs"/(name+"_pres.json"))
        a={r["id"]:bool(r["correct"]) for r in pr["predictions"]}
        assert set(a)==set(b) and len(a)==pr["total"]
        assert sum(a.values())==pr["correct"]==arm["preservation"]
        assert [k for k in b if b[k] and not a[k]]==arm["lost"]
        assert pr["ppl"]==arm["ppl"]

def main():
    report=read(R/"runs/FINAL_REPORT.json")
    protocol=read(R/"protocol.json")
    assert report["complete"] is True and report["sealed_test_opened"] is False
    assert report["promote"] is False and report["model_hashes_unchanged"] is True
    for name,digest in protocol["data_sha256"].items():
        assert sha(R/(name+".json"))==digest,name
    cohort=read(R/"runs/frozen_dev_cohort.json")
    assert not (set(protocol["excluded_task_ids"]) & {r["id"] for r in cohort})
    baseline={}
    for name,summary in report["baselines"].items():
        out=read(R/"runs"/(name+".json"))
        totals=count(out["predictions"],cohort)
        check_counts(out,totals);check_counts(summary,totals)
        assert totals["infrastructure_failures"]==0
        baseline[name]=out["predictions"]
    for field,a,b in [
        ("feedback_vs_no_feedback","v5_no_feedback","v5_feedback"),
        ("resynthesis_vs_feedback","v5_feedback","v5_resynthesis_feedback"),
        ("v5_vs_original_feedback","original_feedback","v5_feedback")]:
        check_counts(report[field],compare(baseline[a],baseline[b]))
    for name,summary in report["interventions"].items():
        out=read(R/"runs"/("intervention_"+name+".json"))
        totals=count(out["predictions"],cohort)
        check_counts(out,totals);check_counts(summary,totals)
        check_counts(summary["paired"],compare(baseline["v5_feedback"],out["predictions"]))
        assert totals["infrastructure_failures"]==0
    selection=read(R/"runs/selection.json")
    assert report["gates"]==selection["gates"]
    assert bool(report["intervention_qualified"])==all(report["gates"].values())
    assert report["intervention_qualified"]==selection["intervention_qualified"]
    if not report["intervention_qualified"]:assert report["write"] is None
    directions=np.load(R/"runs/student_directions.npz")
    assert set(directions.files)=={"functional","native","random","shuffled"}
    norm=np.linalg.norm(directions["functional"])
    for name in directions.files:
        assert directions[name].shape==directions["functional"].shape
        assert np.isfinite(directions[name]).all()
        assert np.isclose(np.linalg.norm(directions[name]),norm,rtol=1e-5,atol=1e-7)
    original=read(R/"SOURCE_PROVENANCE.json")
    for name,meta in original["published_sources"].items():
        assert sha(R/name)==meta["sha256"],name
    info=read(R/"runs/run_info.json")
    assert info["protocol_sha256"]==sha(R/"protocol.json")
    for name,digest in info["source_sha256"].items():
        assert digest==original["original_sources"][name]["sha256"],name
    recovered=verify_recovery(report,protocol)
    verify_preservation(report)
    print(json.dumps({"verified":True,"cohort":len(cohort),"baseline_arms":len(baseline),
                      "intervention_arms":len(report["interventions"]),
                      "prediction_rows":(len(baseline)+len(report["interventions"]))*len(cohort),
                      "exact_reused_generation_rows":recovered,
                      "intervention_qualified":report["intervention_qualified"]},indent=2))
if __name__=="__main__":main()
