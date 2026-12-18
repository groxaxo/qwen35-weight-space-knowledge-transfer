"""Live isolated vLLM benchmark. No gold/key loading or production connections."""
import argparse, hashlib, json, os, subprocess, threading, time, statistics
from collections.abc import Mapping
from importlib.metadata import version
from pathlib import Path
from adaptive import POLICIES, route, decision, record
from design import SETTINGS, LIMIT, params, prompt, read, save, sha

EXPECTED={"vllm":"0.1.dev26393+gf247de72b","torch":"2.14.0+cu132",
          "transformers":"5.24.1","numpy":"2.3.5"}
MANIFEST=Path(__file__).with_name("model_manifest.json")

def verify_model(model):
    for name,digest in read(MANIFEST).items():
        path=model/name
        if not path.is_file() or sha(path)!=digest:
            raise ValueError("Missing or mismatched frozen model file: "+name)

def percentile(xs,q):
    xs=sorted(xs)
    if not xs: return None
    x=q*(len(xs)-1); i=int(x)
    return xs[i]+(xs[min(i+1,len(xs)-1)]-xs[i])*(x-i)

class Telemetry:
    """Physical GPU board power and total used memory; unavailable is null."""
    def __init__(self,selector,interval=.5):
        self.selector=selector
        self.interval=interval
        self.samples=[]
        self.stop=threading.Event()
        self.thread=None
        self.error=None
    def sample(self):
        try:
            ts=time.monotonic()
            p=subprocess.run(["nvidia-smi","-i",self.selector,
              "--query-gpu=memory.used,power.draw","--format=csv,noheader,nounits"],
              check=True,capture_output=True,text=True,timeout=3)
            lines=p.stdout.strip().splitlines()
            if len(lines)!=1: raise ValueError("expected one physical GPU")
            fields=lines[0].split(",")
            def num(x):
                try: return float(x.strip())
                except ValueError: return None
            self.samples.append(dict(t_s=ts-self.start,memory_mib=num(fields[0]),power_w=num(fields[1])))
        except (OSError,ValueError,subprocess.SubprocessError) as e: self.error=type(e).__name__
    def loop(self):
        while not self.stop.is_set():
            self.sample()
            self.stop.wait(self.interval)
    def __enter__(self):
        self.start=time.monotonic()
        if self.selector:
            self.sample()
            self.thread=threading.Thread(target=self.loop,daemon=True)
            self.thread.start()
        return self
    def __exit__(self,*args):
        self.stop.set()
        if self.thread:
            self.thread.join()
            self.sample()
    def summary(self):
        mem=[x["memory_mib"] for x in self.samples if x["memory_mib"] is not None]
        power=[x["power_w"] for x in self.samples if x["power_w"] is not None]
        pairs=[(a,b) for a,b in zip(self.samples,self.samples[1:]) if a["power_w"] is not None and b["power_w"] is not None]
        duration=sum(b["t_s"]-a["t_s"] for a,b in pairs)
        joules=sum((a["power_w"]+b["power_w"])/2*(b["t_s"]-a["t_s"]) for a,b in pairs)
        return dict(gpu_selector=self.selector,samples=len(self.samples),sample_interval_s=self.interval,
          peak_board_vram_mib=max(mem) if mem else None,mean_board_power_w=joules/duration if duration>0 else None,
          peak_board_power_w=max(power) if power else None,board_energy_j=joules if duration>0 else None,
          energy_sample_span_s=duration if duration>0 else None,telemetry_error=self.error)

def encode(tok,row,style):
    ids=tok.apply_chat_template([{"role":"user","content":prompt(row,style)}],
              tokenize=True,add_generation_prompt=True,enable_thinking=False)
    if isinstance(ids,Mapping): ids=ids["input_ids"]
    assert 0<len(ids)<=SETTINGS["max_model_len"]-LIMIT
    return list(ids)

def run_batch(engine, SamplingParams, pack, tokens, style, policy, threshold):
    records={r["id"]:[] for r in pack}
    stages=[]
    t=time.monotonic()
    for i in range(3):
        due=[r for r in pack if route(policy,records[r["id"]],threshold)==i]
        if not due: break
        start=time.monotonic()
        outputs=engine.generate([{"prompt_token_ids":tokens[r["id"]]} for r in due],
          [SamplingParams(**params(r["id"],i)) for r in due],use_tqdm=False)
        for r,out in zip(due,outputs,strict=True):
            ident=r["id"]
            assert list(out.prompt_token_ids)==tokens[ident] and len(out.outputs)==1
            o=out.outputs[0]
            assert o.finish_reason in ("stop","length") and 0<len(o.token_ids)<=LIMIT
            records[ident].append(record(o.text,r["form"],o.finish_reason,len(o.token_ids),len(out.prompt_token_ids)))
        stages.append(dict(draw=i,n=len(due),seconds=time.monotonic()-start))
    assert all(route(policy,rs,threshold) is None for rs in records.values())
    return dict(seconds=time.monotonic()-t,stages=stages,rows=[
           dict(id=r["id"],answer=decision(policy,records[r["id"]],threshold),attempts=records[r["id"]]) for r in pack])

def main(a):
    if a.batch_size not in range(1,49): raise ValueError("batch size must be 1..48")
    reg=read(a.run/"registration.json")
    assert sha(a.run/"questions.json")==reg["questions_sha256"]
    rows=read(a.run/"questions.json")
    assert len(rows)==reg["n"] and len({r["id"] for r in rows})==len(rows)
    pkgs={k:version(k) for k in EXPECTED}
    if pkgs!=EXPECTED and not a.allow_runtime_drift: raise ValueError(f"Original runtime mismatch: {pkgs}")
    print("Verifying pinned model",flush=True)
    verify_model(a.model)
    import torch, vllm
    assert torch.cuda.device_count()==1,"Run within one exclusive GPU allocation"
    config={k:v for k,v in SETTINGS.items() if k!="worker_extension_cls"}
    engine=vllm.LLM(model=str(a.model),**config)
    tok=engine.get_tokenizer()
    tokens={r["id"]:encode(tok,r,a.style) for r in rows}
    # Identical base batches per arm; later rounds are filtered, never padded.
    ordered=sorted(rows,key=lambda r:len(tokens[r["id"]]))
    packs=[]; pack=[]; size=0
    for row in ordered:
        n=len(tokens[row["id"]])
        if len(pack)>=a.batch_size or size+n>SETTINGS["max_num_batched_tokens"]:
            packs.append(pack); pack=[]; size=0
        pack.append(row); size+=n
    if pack: packs.append(pack)
    selector=a.gpu or os.environ.get("CUDA_VISIBLE_DEVICES","")
    if "," in selector or not selector: selector=None
    threshold=reg["calibration"][a.style]["threshold"]
    for policy in a.policies:
        dest=a.out/a.style/policy
        dest.mkdir(parents=True,exist_ok=False)
        # Same non-evaluation smoke prompt per arm; excluded from measurements.
        smoke=dict(id="adaptive-smoke",question="What is 8 minus 3?",form="int")
        smoke_tokens={smoke["id"]:encode(tok,smoke,a.style)}
        s=run_batch(engine,vllm.SamplingParams,[smoke],smoke_tokens,a.style,"single",threshold)
        assert s["rows"][0]["answer"]=="5","smoke parse failed"
        metrics=[]; files=[]; total_tokens=total_input=0
        t=time.monotonic()
        with Telemetry(selector) as tm:
            for i,pack in enumerate(packs):
                data=run_batch(engine,vllm.SamplingParams,pack,tokens,a.style,policy,threshold)
                fn=f"batch-{i:04d}.json"
                save(dest/fn,data); files.append(fn); metrics.append(data["seconds"])
                total_tokens+=sum(x["tokens"] for r in data["rows"] for x in r["attempts"])
                total_input+=sum(x["prompts"] for r in data["rows"] for x in r["attempts"])
                print(a.style,policy,i+1,len(packs),"batch seconds",round(data["seconds"],2),
                      "total output tokens",total_tokens,flush=True)
        wall=time.monotonic()-t
        save(dest/"telemetry.json",tm.samples)
        save(dest/"completed.json",dict(style=a.style,policy=policy,batches=files,packages=pkgs,
               model_manifest_sha256=sha(MANIFEST),registration_sha256=sha(a.run/"registration.json"),
               settings=config,batch_size=a.batch_size,gpu_name=torch.cuda.get_device_name(0),
               metrics=dict(wall_s=wall,decode_batch_s=sum(metrics),p50_batch_s=percentile(metrics,.5),
                    p95_batch_s=percentile(metrics,.95),n_batches=len(packs),
                    latency_scope="per-question" if a.batch_size==1 else "whole batch; not individual request",
                    generated_tokens=total_tokens,input_tokens=total_input,
                    generated_tokens_per_wall_s=total_tokens/wall,questions_per_wall_s=len(rows)/wall,**tm.summary())))
        print("COMPLETE",a.style,policy,flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--model",type=Path,required=True); ap.add_argument("--run",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True); ap.add_argument("--style",choices=("standard","structured"),required=True)
    ap.add_argument("--policies",nargs="+",choices=POLICIES,default=list(POLICIES))
    ap.add_argument("--batch-size",type=int,default=48); ap.add_argument("--gpu")
    ap.add_argument("--allow-runtime-drift",action="store_true")
    a=ap.parse_args()
    if len(set(a.policies))!=len(a.policies): ap.error("duplicate policy")
    main(a)
