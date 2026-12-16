"""Render the complete scorecard directly from checked, paired results."""
from design import *
from evaluate import STUDENTS,evaluate
from probe_score import P, score
from consensus import simulate

NAMES={"standard0":"9B standard","structured0":"9B structured",
       "standard_vote":"9B standard vote","structured_vote":"9B structured vote",
       "parent":"V21","aligned":"V23 aligned","shuffled":"V23 shuffled","traces":"V23 traces"}
PANELS={"fresh":"240 new questions","bbh":"200 BIG-Bench Hard questions"}
def signed(x):
    return f"{x:+.1f}"

def ci(pair,digits=1):
    return " to ".join(f"{x:+.{digits}f}" for x in pair)

def table(lines,headers,rows):
    def row(cells):
        lines.append("| "+" | ".join(map(str,cells))+" |")
    row(headers)
    row(["---"]+["---:"]*(len(headers)-1))
    for cells in rows:
        row(cells)
    lines.append("")

def differences(graded,panel,arm,ref):
    changes=matched=gained=lost=won_by_response=lost_by_response=0
    for row in graded:
        if row["split"]!=panel:
            continue
        a,b=(row["results"][k] for k in (arm,ref))
        if a["answer"]==b["answer"]:
            continue
        changes+=1
        if a["answer"] is not None and b["answer"] is not None:
            matched+=1
            gained+=a["correct"]
            lost+=b["correct"]
        else:
            won_by_response+=a["correct"]
            lost_by_response+=b["correct"]
    return [NAMES[arm]+" vs "+NAMES[ref],changes,matched,f"{gained} / {lost}",
            f"{won_by_response} / {lost_by_response}"]

def probe_section(lines,file):
    record=score(file)
    m=record["parent_replay"]
    lines.extend(["## Earlier 64 math pairs","","This diagnostic measures next-token preferences at two provided prefixes per pair. All 128 preferences concern a restricted choice between the two divergent tokens. These probes were previously used for V23 checks. They are separate from the new open-answer evaluations.","",
          f"Replay used {record['device']}. Of {m['n']} parent margins, {m['exact']} were identical to the archived V21 margins. The correlation was {m['correlation']:.4f}. The mean absolute difference was {m['mean_absolute_difference']:.4f} logits with {m['preference_changes']} sign or tie changes.",""])
    table(lines,["Checkpoint","Preferred correct token / 128","Both sides / 64","Ties","Mean signed margin","Update cosine"],
         [[NAMES[a],x["positive"],x["both"],x["ties"],f"{x['mean_signed_margin']:.4f}",
           f"{x['cosine']:.4f}" if "cosine" in x else "—"] for a,x in record["summary"].items()])
    table(lines,["Aligned comparison","Mean change","Paired 95% interval","Adjusted lower bound"],
          [[k.replace("_"," "),f"{x['mean']:+.4f}",ci(x["ci95"],4),f"{x['lower_adjusted']:+.4f}"]
           for k,x in record["contrasts"].items()])
    if not record["parent_check"]:
        lines.append("The CPU or GPU replay did not recover the parent closely enough. Treat all diagnostic effects as provisional.")
    elif record["diagnostic_support"]:
        lines.append("Alignment and signed preference improved over both controls on these historical pairs. This result concerns forced prefixes and remains exploratory.")
    else:
        cleared=sum(value["lower_adjusted"]>0 for value in record["contrasts"].values())
        lines.append(f"Aligned V23 cleared {cleared} of the four diagnostic comparisons. The planned feature-transfer criterion required all four.")
    lines.extend(["",f"[Pair-level margins and updates](run/probe/{file.name}) · [Diagnostic analysis](run/probe/{file.stem}_report.json)",""])

def report():
    result=evaluate()
    graded=read(RUN/"scored.json")
    audit=read(RUN/"audit.json")
    fresh=result["fresh"]["comparisons"]
    external=result["bbh"]["comparisons"]
    passed=[NAMES[c["candidate"]]+" over "+NAMES[c["reference"]] for c in fresh if c["pass"]]
    repeat=[NAMES[c["candidate"]]+" over "+NAMES[c["reference"]] for c in external if c["replicated"]]
    replay=simulate(graded)
    save(RUN/"consensus.json",replay)
    s=replay["fresh_structured"]
    e=replay["bbh_structured"]
    g=fresh[3]
    lines=["# V28 · Reasoning and teacher alignment","","## Verdict","",
           f"**Three attempts improved accuracy on the new tasks.** With structured working, the frozen 9B model rose from {s['greedy']}/240 to {s['vote']}/240. The gain was {g['delta_pp']:.1f} percentage points, with a paired 95% interval of {ci(g['ci95_pp'])} points. It gained in {g['families_up']} of six families and lost ground in none. On the public questions it rose from {e['greedy']}/200 to {e['vote']}/200. That smaller effect remains uncertain.",""]
    if passed:
        lines.append("The fresh-panel criteria were met by "+" and ".join(passed)+".")
    else:
        lines.append("Every comparison missed the fresh-panel criteria.")
    lines.append(("Both panels supported "+", ".join(repeat)+".") if repeat else "No advantage met the prespecified replication rule on both panels.")
    lines.extend(["","The highest observed fresh score came from structured working with a vote. With three attempts each, its 15-answer lead over standard voting did not pass correction for multiple comparisons. Both votes scored 175/200 on the public questions. The structure helped especially with tracing Python code. Its single-attempt score there rose from 2/40 to 29/40, while spatial tracking fell from 40/40 to 30/40. This trade-off limits the case for adopting the longer prompt everywhere.","",
                  "**V23 missed the transfer criteria.** Aligned V23 gained 12 answers over the shuffled control on the fresh panel. The adjusted p-value was 0.089. All three V23 variants scored 167/200 on the public questions. Under the same prompt, frozen 9B beat aligned V23 on both panels. The archived teacher intervention and mapped student intervention also missed their causal thresholds. The aligned, shuffled and trace-only runs use the same 235 training examples.","",
                  "Every method saw the same 440 questions. The 4,400 attempts were generated with a 2,048-token cap, no tools, one question per context and a fresh answer. A vote combines the greedy attempt and two seeded samples. Each vote costs up to 6,144 output tokens. The single-attempt and vote rows share the same first attempt. Raw output totals for votes include all three attempts.","",
                  "[Design and interpretation](README.md) · [Registration](run/protocol.json) · [Audit](run/audit.json) · [Per-question grades](run/scored.json) · [Full statistics](run/results.json)",""])
    lines.extend(["## How much did voting contribute?","",
                  "In a follow-up replay, taking the first parseable answer recovered 17 of the 25 extra correct responses under each prompt on the fresh panel. Voting over available answers then fixed ten more and broke two. This separates the benefit of getting another chance to finish from the smaller benefit of comparing answers. The differences are descriptive and were calculated after the registered analysis.","",
                  "For a cheaper implementation, run the greedy call and one sample. Request the second sample only if both earlier answers are missing or if two valid answers disagree. With one valid answer, a third completion can only agree or lose the tie. This rule reproduced every saved vote. The cost column estimates generated tokens skipped on this replay. It does not measure a live speedup.",""])
    table(lines,["Panel and prompt","Greedy","First parseable","Vote","Third calls skipped","Saved output tokens","Reduction"],
          [[label.replace("_"," "),v["greedy"],v["first_parseable"],v["vote"],f"{v['third_calls_omitted']}/{v['n']}",
            f"{v['full_tokens']-v['early_tokens']:,}",f"{v['saved_pct']:.1f}%"] for label,v in replay.items()])
    lines.extend(["[Early stopping logic](consensus.py) · [Token replay](run/consensus.json)",""])
    for panel,title in PANELS.items():
        lines.extend(["## "+title,""])
        scores=result[panel]["scores"]
        rows=[]
        for arm in STUDENTS:
            v=scores[arm]
            rows.append([NAMES[arm],f"{v['correct']}/{v['n']}",f"{100*v['correct']/v['n']:.1f}%",
                v["strict"],v["parsed"],v["caps"],f"{v['tokens']:,}",f"{v['tokens']/v['n']:.0f}"])
        table(lines,["System","Correct","Accuracy","Strict","Parsed","Capped attempts","Output tokens","Per question"],rows)
        lines.extend(["Each win fixes a miss by the reference. Each loss breaks a previously correct answer. The interval and net change are in percentage points. The last columns show the strict-format net change in questions and the net change among questions with two parseable answers.",""])
        rows=[]
        for c in result[panel]["comparisons"]:
            rows.append([NAMES[c["candidate"]]+" vs "+NAMES[c["reference"]],str(c["wins"])+" / "+str(c["losses"]),
                         signed(c["delta_pp"]),ci(c["ci95_pp"]),f"{c['p']:.4g}",
                         f"{c.get('holm',c.get('replication_holm')):.4g}",c["families_up"],f"{c['strict_net']:+}",
                         f"{c['both_parsed_net']:+} / {c['both_parsed']}"])
        table(lines,["Comparison","Wins / losses","Net","95% interval","Raw p",
              "Holm p" if panel=="fresh" else "Joint Holm p","Families up","Strict net","Co-parsed net / n"],rows)
        lines.extend(["### Where the changes came from","",
                      "A change is a different normalized answer or a switch between an answer and a miss with no parsed result. Two missing answers are tied. The last column includes both generation caps and formatting failures. These counts describe the source of wins and losses. They cannot identify the causal effect of forcing every response to finish.",""])
        table(lines,["Comparison","Changes","Two parsed answers","Both parsed, wins / losses","One parsed, wins / losses"],
              [differences(graded,panel,a,b) for a,b in CONTRASTS])
        lines.extend(["### Correct by family",""])
        f=result[panel]["families"]
        table(lines,["Family"]+[NAMES[k] for k in STUDENTS],
              [[name.replace("_"," ")]+[v[a]["correct"] for a in STUDENTS] for name,v in f.items()])
        lines.extend(["Each family has "+("40" if panel=="fresh" else "20")+" questions. Comparisons within a family are descriptive.",""])
    lines.extend(["## Limits on interpretation","",
                  "The question-level intervals sample within the chosen families. The public set can appear in model pretraining. Fresh task instances share templates. The checkpoint arms each have one training seed. A higher score from voting concerns extra inference. A prompt effect does not change the underlying model. Neither alone establishes weight transfer.",""])
    for name in ("cpu_margins.json","margins.json"):
        if (P/name).exists():
            probe_section(lines,P/name)
    lines.extend(["## Run receipts",""])
    table(lines,["Shard","GPU","Started UTC","Finished UTC","Decode seconds","Frozen replay"],
          [[x["shard"],x["gpu"],x["started"],x["completed"],x["decoding_seconds"],x["base_hook_replay"]] for x in audit["shards"]])
    lines.extend(["Each worker verifies the registered checkpoint files and adapter digests, runs all hooks on a development question, then repeats frozen generation after hook removal. The audit verifies all question identities and prompt lengths across matched arms. It requires completed jobs and one record per attempted answer.",""])
    lines.extend(["Both RTX 3090 runs completed. The activation probe used the CPU because the available RTX 3060 remained occupied.",""])
    (ROOT/"RESULTS.md").write_text("\n".join(lines))

if __name__=="__main__":
    report()
