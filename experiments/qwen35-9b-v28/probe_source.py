"""Read the pinned weights and stream only the required tensors to a GPUQ worker."""
from design import *
import sys, datetime, struct
from collections import Counter
from contextlib import ExitStack

PROBES=PREV/"math_transfer/data/probe_confirmation.json"
SPEC=RUN/"probe"/"spec.json"
TEXT="model.language_model."
INSTRUCTION="\n\nShow a concise derivation, then put the exact result on a final line beginning with Final answer:."

def inputs(tok,row):
    a,b=[tok.encode(row["prefix"]+x+"\n",add_special_tokens=False) for x in row["answers"]]
    split=next(i for i,(x,y) in enumerate(zip(a,b)) if x!=y)
    def ids(p):
        text=tok.apply_chat_template([dict(role="user",content=p+INSTRUCTION)],tokenize=False,
                                     add_generation_prompt=True,enable_thinking=False)
        return tok.encode(text,add_special_tokens=False)+a[:split]
    return dict(id=row["id"],family=row["family"],sequences=[ids(p) for p in row["prompts"]],pair=[a[split],b[split]])

def stream(sources,steps):
    for step in steps:
        for key,r in step.items():
            src=sources[r["file"]]
            if "indices" in r:
                block=2*r["shape"][1]
                rows=[]
                for index in r["indices"]:
                    src.seek(r["offset"]+block*index)
                    rows.append(src.read(block))
                data=b"".join(rows)
            else:
                src.seek(r["offset"])
                data=src.read(r["size"])
            check(len(data)==r["size"])
            yield r,data

def main(mode):
    protocol=read(RUN/"protocol.json")
    files=sorted(MODEL.glob("model.safetensors-*-of-*.safetensors"))
    with ExitStack() as stack:
        sources={p.name:stack.enter_context(p.open("rb")) for p in files}
        if mode=="stream":
            spec=read(SPEC)
            for r,data in stream(sources,spec["steps"]):
                check(hashlib.sha256(data).hexdigest()==r["sha256"])
                sys.stdout.buffer.write(data)
            return
        check(mode=="prepare" and not SPEC.exists())
        from transformers import AutoTokenizer
        from math import prod
        verify(protocol,models=True)
        probes=read(PROBES)
        bridge=read(V23/"student_bridge.json")
        check(sha(V23/"teacher_scan.json")==bridge["inputs"]["teacher_sha256"])
        check(sha(V23/"teacher_pairs.npz")==bridge["inputs"]["teacher_data_sha256"])
        check(sha(V23/"student_bridge.json")==protocol["training"]["aligned"]["bridge_sha256"])
        check([r["id"] for r in probes]==[r["id"] for r in bridge["confirmation"]] and len(probes)==64)
        check(not {r["id"] for r in probes}.intersection(r["id"] for r in read(PREV/"math_transfer/data/probe_discovery.json")))
        tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
        rows=[inputs(tok,r) for r in probes]
        embed=sorted({i for r in rows for seq in r["sequences"] for i in seq})
        logits=sorted({i for r in rows for i in r["pair"]})
        steps=[{} for _ in range(34)]
        for name,src in sources.items():
            n=int.from_bytes(src.read(8),"little")
            header=json.loads(src.read(n))
            for key,x in header.items():
                indices=None
                if key==TEXT+"embed_tokens.weight":
                    j,short,indices=0,"embedding",embed
                elif key==TEXT+"norm.weight":
                    j,short=33,"norm"
                elif key=="lm_head.weight":
                    j,short,indices=33,"head",logits
                elif key.startswith(TEXT+"layers."):
                    layer,short=key.removeprefix(TEXT+"layers.").split(".",1)
                    j=int(layer)+1
                else:
                    continue
                check(x["dtype"] in ("BF16","F32"),key)
                start,end=x["data_offsets"]
                item=dict(file=name,offset=8+n+start,size=end-start,shape=x["shape"],dtype=x["dtype"])
                if indices:
                    check(x["dtype"]=="BF16")
                    item.update(indices=indices,shape=[len(indices),x["shape"][1]],size=2*len(indices)*x["shape"][1])
                check(item["size"]==prod(item["shape"])*(2 if x["dtype"]=="BF16" else 4))
                steps[j][short]=item
        for r,data in stream(sources,steps):
            r["sha256"]=hashlib.sha256(data).hexdigest()
        check(all(steps))
        spec=dict(created=datetime.datetime.now(datetime.timezone.utc).isoformat(),steps=steps,rows=rows,
                  text_config=read(MODEL/"config.json")["text_config"],groups=protocol["training"]["aligned"]["groups"],
                  adapters=protocol["adapters"],
                  teacher_pairs=bridge["inputs"]["teacher_data_sha256"],bridge=sha(V23/"student_bridge.json"),
                  protocol=sha(RUN/"protocol.json"),probes=sha(PROBES),
                  readout="Exploratory. Signed average first-divergent-token margin over both sides per pair. Cosine of applied residual differences vs mapped teacher target differences, averaged over two layers. Compare aligned to shuffled and traces. Require positive paired lower bounds for both measures and both controls for diagnostic support. No causal upgrade.")
        save(SPEC,spec)
        print("Prepared",sha(SPEC),Counter(r["family"] for r in rows),max(len(x) for r in rows for x in r["sequences"]))
if __name__=="__main__":
    main(sys.argv[1])
