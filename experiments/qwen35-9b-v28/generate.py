"""Run under GPUQ on two one-GPU shards. No answer key is parsed in this process."""
from collections.abc import Mapping
from datetime import datetime, timezone
from importlib.metadata import version
import sys, time
from design import *

def now():
    return datetime.now(timezone.utc).isoformat()

def encode(tok,row,style):
    ids=tok.apply_chat_template([{"role":"user","content":prompt(row,style)}],
                               tokenize=True,add_generation_prompt=True,enable_thinking=False)
    if isinstance(ids, Mapping):
        ids=ids["input_ids"]
    check(0<len(ids)<=SETTINGS["max_model_len"]-LIMIT)
    return list(ids)

def batches(rows,tokens):
    pack=[]
    size=0
    for row in sorted(rows,key=lambda r:len(tokens[r["id"]]["structured"])):
        n=max(map(len,tokens[row["id"]].values()))
        if len(pack)>=SETTINGS["max_num_seqs"] or size+n>SETTINGS["max_num_batched_tokens"]:
            yield pack
            pack=[]
            size=0
        pack.append(row["id"])
        size+=n
    if pack:
        yield pack

def install(engine,student,protocol):
    parent=None if student=="frozen" else str(PARENT)
    path=groups=None
    if student in TARGETED:
        path=str(model_paths()[student])
        groups=protocol["training"][student]["groups"]
    state=engine.collective_rpc("math_student",args=(parent,path,groups,None))
    check(state==[dict(parent=bool(parent),targeted=bool(path),weight_patch=False)],str(state))
    return state[0]

def main(shard):
    check(shard in (0,1))
    start=now()
    protocol=read(RUN/"protocol.json")
    signature=sha(RUN/"protocol.json")
    print("Verifying",shard,signature,start,flush=True)
    verify(protocol,models=True)
    rows=[r for r in read(RUN/"questions.json") if r["shard"]==shard]
    check(len(rows)==220 and all(set(r)=={"id","form","question","shard"} for r in rows))
    import vllm
    import torch
    engine=vllm.LLM(model=str(MODEL),**SETTINGS)
    tok=engine.get_tokenizer()
    tokens={r["id"]:{s:encode(tok,r,s) for s in STYLES} for r in rows}
    packs=list(batches(rows,tokens))
    env=dict(shard=shard,started=start,protocol=signature,packs=packs,
             gpu=torch.cuda.get_device_name(0),packages={k:version(k) for k in ("vllm","torch","transformers","numpy")})
    print("READY",shard,len(packs),"packs",env["gpu"],env["packages"])
    output=RUN/"raw"/str(shard)
    save(output/"runtime.json",env)
    # First verify native decoding and all hooks on non-evaluation prompts, before running either panel.
    test=dict(question="What is 8 minus 3?",form="int")
    smoke=[]
    for student in ("frozen","parent",*TARGETED,"frozen"):
        state=install(engine,student,protocol)
        req={"prompt_token_ids":encode(tok,test,"structured")}
        ans=engine.generate([req],vllm.SamplingParams(**params("smoke",0)),use_tqdm=False)[0].outputs[0]
        check(len(ans.token_ids)>0 and ans.finish_reason=="stop","development decode failed")
        smoke.append(dict(student=student,state=state,text=ans.text,tokens=len(ans.token_ids)))
    check(smoke[0]==smoke[-1],"base replay changed after removing hooks")
    save(output/"smoke.json",smoke)
    print("SMOKE passed, including frozen replay after hook removal")
    order=["standard0","structured0","parent","aligned","traces","shuffled",
           "standard1","structured1","standard2","structured2"]
    if shard==1:
        order=["structured0","standard0","shuffled","traces","aligned","parent",
               "structured1","standard1","structured2","standard2"]
    check(set(order)==set(ARMS))
    for arm in order:
        student,style,i=ARMS[arm]
        state=install(engine,student,protocol)
        for batch,ids in enumerate(packs):
            dest=output/arm/f"{batch:02d}.json"
            if dest.exists():
                old=read(dest)
                check(old["protocol"]==signature and old["arm"]==arm and [x["id"] for x in old["rows"]]==ids)
                continue
            t=time.monotonic()
            inputs=[{"prompt_token_ids":tokens[k][style]} for k in ids]
            settings=[vllm.SamplingParams(**params(k,i)) for k in ids]
            outputs=engine.generate(inputs,settings,use_tqdm=False)
            data=[]
            for k,out in zip(ids,outputs,strict=True):
                check(list(out.prompt_token_ids)==tokens[k][style] and len(out.outputs)==1)
                o=out.outputs[0]
                check(o.finish_reason in ("stop","length") and 0<len(o.token_ids)<=LIMIT)
                data.append(dict(id=k,seed=seed_for(k,i),prompt_tokens=len(out.prompt_token_ids),
                                 tokens=len(o.token_ids),finish=o.finish_reason,text=o.text))
            sec=round(time.monotonic()-t,3)
            save(dest,dict(protocol=signature,arm=arm,shard=shard,batch=batch,hooks=state,seconds=sec,finished=now(),rows=data))
            print(now(),arm,batch+1,"/",len(packs),len(data),"rows",sum(a["tokens"] for a in data),"tokens",sec,"s",flush=True)
    save(output/"completed.json",dict(protocol=signature,completed=now(),arm_order=order,shard=shard))
    print("DONE",shard,now())

if __name__=="__main__":
    main(int(sys.argv[1]))
