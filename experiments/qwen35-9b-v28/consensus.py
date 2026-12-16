"""Post-study token accounting. The exit condition cannot change the registered vote."""
from itertools import product
import json
from design import RUN,check,read,save
from grade import vote,extract

def resolved(a,b):
    # An agreement already has two votes. A lone valid answer wins any future tie.
    if a==b:
        return a
    if a is None:
        return b
    if b is None:
        return a
    return None

def choose(get_attempt):
    """Pass a callable returning one parsed answer or None for index 0, 1 or 2."""
    a,b=get_attempt(0),get_attempt(1)
    accepted=resolved(a,b)
    if accepted is not None:
        return accepted
    c=get_attempt(2)
    if a is None:
        return c
    return b if b==c else a

def check_policy():
    for triplet in product([None,"0","1","2"],repeat=3):
        seen=[]
        def attempt(i):
            seen.append(i)
            return triplet[i]
        check(choose(attempt)==vote(triplet))
        check(seen in ([0,1],[0,1,2]))

def simulate(graded):
    check_policy()
    out={}
    for split in ("fresh","bbh"):
        for style in ("standard","structured"):
            full=used=retry=0
            omitted=fixed=lost=wins=losses=n=correct=first=greedy=0
            for x in graded:
                if x["split"]!=split:
                    continue
                n+=1
                r=x["results"]
                draws=[r[style+str(i)] for i in range(3)]
                answers=[v["answer"] for v in draws]
                called=[]
                def get_attempt(i):
                    called.append(i)
                    return answers[i]
                selected=choose(get_attempt)
                check(selected==r[style+"_vote"]["answer"])
                correct+=selected==x["gold"]
                greedy+=answers[0]==x["gold"]
                first_answer=None
                for record in draws:
                    retry+=record["tokens"]
                    if record["answer"] is not None:
                        first_answer=record["answer"]
                        break
                first+=first_answer==x["gold"]
                wins+=int(selected==x["gold"] and first_answer!=x["gold"])
                losses+=int(selected!=x["gold"] and first_answer==x["gold"])
                fixed+=int(answers[0] is None and first_answer==x["gold"])
                if len(called)==2:
                    omitted+=1
                used+=sum(draws[i]["tokens"] for i in called)
                full+=r[style+"_vote"]["tokens"]
            check(first-greedy==fixed and correct-first==wins-losses)
            out[split+"_"+style]=dict(n=n,greedy=greedy,first_parseable=first,vote=correct,
                new_answers_correct=fixed,vote_wins_vs_first=wins,vote_losses_vs_first=losses,
                first_tokens=retry,full_tokens=full,early_tokens=used,third_calls_omitted=omitted,
                saved_pct=100*(full-used)/full)
    return out

if __name__=="__main__":
    result=simulate(read(RUN/"scored.json"))
    save(RUN/"consensus.json",result)
    print(json.dumps(result,indent=2))
