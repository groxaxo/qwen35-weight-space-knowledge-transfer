#!/usr/bin/env python3
"""Rebuild publication figures/tables from released V5 evidence; no inference."""
from pathlib import Path
import argparse
import json
import math
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

def tex(s):
    mapping = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
               "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
               "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
               "×": r"\(\times\)", "₂": r"\textsubscript{2}",
               "₃": r"\textsubscript{3}", "−": "-", "—": "---", "–": "--"}
    return "".join(mapping.get(c, c) for c in str(s))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=REPO / "experiments/v5/evidence")
    ap.add_argument("--audit", type=Path, default=REPO / "experiments/v5/analysis/derived/audit.json")
    args = ap.parse_args()
    load = lambda p: json.loads(p.read_text(encoding="utf-8"))
    final = load(args.source / "runs/final_results.json")["arms"]
    validation = load(args.source / "runs/validation_results.json")["arms"]
    optimization = load(args.source / "runs/optimization.json")
    cases = {r["id"]: r for r in load(args.source / "sealed_test.json")["cases"]}
    audit = load(args.audit)
    facts = {r["id"]: r for r in (json.loads(l) for l in (REPO / "data/edit_train.jsonl").read_text().splitlines())}
    figures, tables = HERE / "figures", HERE / "tables"
    figures.mkdir(exist_ok=True)
    tables.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "axes.titlesize": 10})
    arms = ["base", "v3", "v4", "v5", "teacher_4b"]
    names = ["Base\n0.8B", "V3", "V4", "V5", "Reference\n4B"]
    colors = ["#abb6c1", "#6c879d", "#496d88", "#12669a", "#cf8b28"]
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 3.0), layout="constrained")
    for ax, key, title in zip(axs, ["edited", "preservation"],
                             ["Selected associations: 54 phrasings", "Preservation: 30 short-answer controls"]):
        values = [final[a]["counts"][key] for a in arms]
        rates = [100*v["correct"]/v["total"] for v in values]
        bars = ax.bar(np.arange(5), rates, color=colors, width=.64, edgecolor="white")
        bars[-1].set_hatch("//")
        for i,(v,r) in enumerate(zip(values,rates)):
            ax.text(i, r+2.1, f'{v["correct"]}/{v["total"]}', ha="center", va="bottom", fontsize=9)
        ax.set(xticks=np.arange(5), xticklabels=names, ylim=(0,112), yticks=[0,25,50,75,100], title=title)
        ax.set_ylabel("Strict short-answer accuracy (%)")
        ax.grid(axis="y", alpha=.17)
        ax.set_axisbelow(True)
    fig.savefig(figures/"outcomes.pdf", bbox_inches="tight")
    fig.savefig(figures/"outcomes.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fact_ids = sorted({r["fact_id"] for r in cases.values() if r.get("fact_id")})
    matrix = np.array([[sum(p["correct"] for p in final[a]["predictions"] if p.get("fact_id")==fid)
                        for a in arms] for fid in fact_ids])
    labels = [facts[f]["subject"] + " / " + facts[f]["relation_name"] for f in fact_ids]
    cmap = ListedColormap(["#f2f3f4", "#d9e5ef", "#8db4d0", "#185f8e"])
    fig,ax = plt.subplots(figsize=(7.1, 5.6), layout="constrained")
    ax.imshow(matrix, cmap=cmap, norm=BoundaryNorm([-.5,.5,1.5,2.5,3.5], 4), aspect="auto")
    ax.set(xticks=np.arange(5), xticklabels=["Base 0.8B","V3","V4","V5","Reference 4B"],
           yticks=np.arange(len(labels)), yticklabels=labels)
    ax.tick_params(axis="both",length=0)
    ax.xaxis.tick_top()
    for i in range(len(labels)):
        for j in range(5):
            ax.text(j,i,str(matrix[i,j]),ha="center",va="center",
                    color="white" if matrix[i,j]==3 else "#17242f",fontsize=9)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title("Correct answers out of three fixed phrasings per association",pad=30)
    fig.savefig(figures/"fact_matrix.pdf",bbox_inches="tight")
    fig.savefig(figures/"fact_matrix.png",dpi=180,bbox_inches="tight")
    plt.close(fig)

    stats = optimization["stats"]
    fig,axs = plt.subplots(1,2,figsize=(7.1,2.75),layout="constrained")
    axs[0].plot([s["step"] for s in stats],[s["edit_ce"] for s in stats],color="#12669a",marker=".",label="Answer-token CE")
    axs[0].set(yscale="log",xlabel="Optimizer update",ylabel="Minibatch cross-entropy",title="Logged optimization samples")
    axs[0].grid(alpha=.17)
    steps = [100,200,350]
    axs[1].plot(steps,[100*validation[f"v5_step{s}"]["counts"]["edited"]["correct"]/36 for s in steps],
                color="#12669a",marker="o",label="Factual questions (36)")
    axs[1].plot(steps,[100*validation[f"v5_step{s}"]["counts"]["preservation"]["correct"]/24 for s in steps],
                color="#cf8b28",marker="s",linestyle="--",label="Controls (24)")
    axs[1].set(xlabel="Candidate update",ylabel="Strict accuracy (%)",ylim=(60,105),xticks=steps,title="Validation, used for selection")
    axs[1].legend(frameon=False,fontsize=8,loc="lower right")
    axs[1].grid(alpha=.17)
    fig.savefig(figures/"optimization.pdf",bbox_inches="tight")
    fig.savefig(figures/"optimization.png",dpi=180,bbox_inches="tight")
    plt.close(fig)

    rows=[]
    for fid in fact_ids:
        r=facts[fid]
        en=[x for x in load(args.source/"training.json")["facts"] if x["fact_id"]==fid and x["language"]=="en"][0]["answer"]
        es=[x for x in load(args.source/"training.json")["facts"] if x["fact_id"]==fid and x["language"]=="es"][0]["answer"]
        counts=[str(sum(p["correct"] for p in final[a]["predictions"] if p.get("fact_id")==fid)) for a in arms]
        rows.append(" & ".join([tex(r["subject"]),tex(r["relation_name"]),tex(en),tex(es)]+counts)+r" \\")
    (tables/"fact_rows.tex").write_text("\n".join(rows)+"\n",encoding="utf-8")
    rows=[]
    preds={a:{p["id"]:p for p in final[a]["predictions"]} for a in arms}
    for cid,c in sorted(cases.items(),key=lambda kv:int(kv[0].split("_")[-1]) if kv[0].startswith("test_ctrl_") else -1):
        if c.get("fact_id"):continue
        prompt=c["prompt"].removesuffix(" Reply with only the answer.")
        status=[str(int(preds[a][cid]["correct"])) for a in arms]
        rows.append(" & ".join([tex(cid.replace("test_ctrl_","")),tex(prompt)]+status)+r" \\")
    (tables/"control_rows.tex").write_text("\n".join(rows)+"\n",encoding="utf-8")
    rows=[]
    for key,label in [("training.json","Training"),("validation.json","Validation"),("sealed_test.json","Final questions"),
                      ("protocol.json","Original protocol"),("runs/final_results.json","Final predictions")]:
        rows.append(tex(label)+r" & \texttt{\scriptsize "+audit["input_sha256"][key][:32]+r"\\ "+audit["input_sha256"][key][32:]+r"} \\")
    # Use a simple verbatim-like table for long hashes in the actual manuscript.
    print(json.dumps({"figures":3,"facts":len(fact_ids),"controls":sum(not c.get("fact_id") for c in cases.values())}))

if __name__=="__main__":
    main()
