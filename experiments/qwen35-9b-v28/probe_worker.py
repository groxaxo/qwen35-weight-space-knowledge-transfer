"""Layerwise BF16 replay of V23's 64 confirmation pairs. CUDA runs through GPUQ."""
import hashlib,json,subprocess,sys,time
from pathlib import Path
from functools import partial
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
import transformers
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5DecoderLayer,Qwen3_5TextRotaryEmbedding,Qwen3_5RMSNorm,Qwen3_5TextConfig)
from design import model_paths

CPU="--cpu" in sys.argv
D="cpu" if CPU else "cuda:0"
BF=torch.bfloat16
HERE=Path(__file__).resolve().parent
DATA=HERE/"run/probe"

def check(test,msg="invalid replay"):
    if not test:
        raise RuntimeError(msg)

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def receive(pipe,spec):
    result={}
    for name,x in spec.items():
        buf=bytearray(x["size"])
        check(pipe.readinto(buf)==len(buf),name)
        check(hashlib.sha256(buf).hexdigest()==x["sha256"],"stream mismatch "+name)
        dtype=BF if x["dtype"]=="BF16" else torch.float32
        result[name]=torch.frombuffer(buf,dtype=dtype).view(x["shape"]).to(D)
    return result

class CpuLinear(torch.nn.Module):
    """FP32 accumulation on CPUs without native BF16 matrix multiplication."""
    def __init__(self, source):
        super().__init__()
        self.weight=source.weight.float()
        self.bias=source.bias.float() if source.bias is not None else None
    def forward(self,x):
        return F.linear(x.float(),self.weight,self.bias).to(x.dtype)

def cpu_matmul(net):
    for name,module in net.named_children():
        if isinstance(module,torch.nn.Linear):
            setattr(net,name,CpuLinear(module))
        else:
            cpu_matmul(module)

def update(weights,layer,channels,ends,store,module,args,native):
    positions=(torch.arange(len(ends),device=D),ends)
    x=args[0][positions].float()
    base=native[positions]
    code=F.linear(F.rms_norm(x,(x.size(-1),)),weights[layer+".encode.weight"]).tanh()
    delta=F.linear(code,weights[layer+".decode.weight"])
    if channels is not None:
        delta=torch.zeros_like(base,dtype=torch.float32).index_copy_(1,channels,delta)
    limit=.08*base.float().square().mean(1,keepdim=True).sqrt()
    rms=delta.square().mean(1,keepdim=True).clamp_min(1e-12).sqrt()
    actual=base+(delta*(limit/rms).clamp(max=1)).to(base.dtype)
    if channels is not None:
        store.append((actual.float()-base.float()).index_select(1,channels).cpu())
    native[positions]=actual
    return native

@torch.inference_mode()
def run(spec,stream):
    tick=time.monotonic()
    device="CPU, BF16 with FP32 linear accumulation" if CPU else torch.cuda.get_device_name(0)
    print("Streaming BF16 probe",device,torch.__version__,transformers.__version__)
    weights={}
    paths=model_paths()
    for name,digest in spec["adapters"].items():
        path=paths[name]
        check(sha(path)==digest,name)
        weights[name]=load_file(str(path),device=D)
    config=Qwen3_5TextConfig(**spec["text_config"])
    config._attn_implementation="eager"
    config.use_cache=False
    rotary=Qwen3_5TextRotaryEmbedding(config).to(D)
    norm=Qwen3_5RMSNorm(config.hidden_size,eps=config.rms_norm_eps).to(device=D,dtype=BF)
    steps=spec["steps"]
    embed=receive(stream,steps[0])["embedding"]
    embed_ids=steps[0]["embedding"]["indices"]
    seqs=[s for row in spec["rows"] for s in row["sequences"]]
    width=max(map(len,seqs))
    idx=torch.tensor([[embed_ids.index(k) for k in s]+[0]*(width-len(s)) for s in seqs],device=D)
    endpoints=torch.tensor([len(s)-1 for s in seqs],device=D)
    states={"parent":F.embedding(idx,embed)}
    residuals={}
    batch=16 if CPU else 4
    pos=torch.arange(width,device=D)[None,:].expand(batch,-1)
    positions=rotary(states["parent"][:batch],pos[None].expand(3,-1,-1))
    mask=torch.full((1,1,width,width),torch.finfo(BF).min,device=D,dtype=BF).triu(1)
    peak=0
    for i in range(32):
        lid=str(i)
        state=receive(stream,steps[i+1])
        with torch.device("meta"):
            layer=Qwen3_5DecoderLayer(config,i)
        layer.load_state_dict(state,strict=True,assign=True)
        layer.eval()
        if CPU:
            cpu_matmul(layer)
        if i==25:
            for key in weights:
                if key!="parent":
                    states[key]=states["parent"].clone()
        channels=torch.tensor(spec["groups"][lid],device=D) if lid in spec["groups"] else None
        for arm,hidden in states.items():
            mapped=channels is not None and arm!="parent"
            local=weights[arm] if mapped else weights["parent"]
            capture=[]
            for offset in range(0,len(seqs),batch):
                section=slice(offset,offset+batch)
                hook=None
                if lid+".encode.weight" in local:
                    hook=layer.mlp.register_forward_hook(partial(update,local,lid,channels if mapped else None,
                                                                 endpoints[section],capture))
                hidden[section]=layer(hidden[section],position_embeddings=positions,position_ids=pos,
                    attention_mask=mask if config.layer_types[i]=="full_attention" else None,use_cache=False)
                if hook is not None:
                    hook.remove()
            if mapped:
                residuals.setdefault(arm,{})[lid]=torch.cat(capture).tolist()
        del layer,state
        if not CPU:
            torch.cuda.synchronize()
            peak=max(peak,torch.cuda.max_memory_allocated())
        print("layer",i,"finished",round(time.monotonic()-tick,1),"s",round(peak/2**20),"MiB")
    head=receive(stream,steps[-1])
    norm.weight.copy_(head["norm"])
    words=steps[-1]["head"]["indices"]
    pairs=torch.tensor([[words.index(k) for k in row["pair"]] for row in spec["rows"] for _ in range(2)],device=D)
    out={}
    for arm,hidden in states.items():
        last=hidden[torch.arange(len(seqs),device=D),endpoints]
        logits=F.linear(norm(last),head["head"]).float().gather(1,pairs)
        check(bool(torch.isfinite(logits).all()))
        out[arm]=(logits[:,0]-logits[:,1]).view(-1,2).cpu().tolist()
    return dict(device=device,torch=torch.__version__,transformers=transformers.__version__,
                seconds=time.monotonic()-tick,peak_bytes=peak,worker=sha(Path(__file__)),spec=sha(DATA/"spec.json"),
                margins=out,residuals=residuals)

def main():
    spec=json.loads((DATA/"spec.json").read_text())
    check(sha(DATA/"spec.json")==sys.argv[1],"wrong receipt")
    cmd=[sys.executable,"-B",str(HERE/"probe_source.py"),"stream"]
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as proc:
        try:
            result=run(spec,proc.stdout)
            check(proc.stdout.read(1)==b"" and proc.wait()==0,"source failed")
        finally:
            proc.stdout.close()
    dest=DATA/("cpu_margins.json" if CPU else "margins.json")
    tmp=dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,allow_nan=False))
    tmp.replace(dest)
    print("Complete",result["seconds"],"s",sha(dest))
if __name__=="__main__":
    main()
