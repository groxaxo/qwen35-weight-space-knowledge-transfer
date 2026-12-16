"""V28 locked model and inference design, shared by preparation, inference and audit."""
import hashlib, json, os
from pathlib import Path
from tasks import FORM

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"
PREV = ROOT.parent
V23 = PREV/"v23/run"
PARENT = PREV/"v21/run/solver_steps/v21_solver_steps.safetensors"
MODEL = PREV/"v27/local-model"
TARGETED = ("aligned","traces","shuffled")
STYLES = {
    "standard": "Show a concise derivation, then give the exact result.",
    "structured": (
        "Solve carefully using a compact working record. Identify the requested output and the "
        "constraints that determine it. Represent changing quantities explicitly in a short table, "
        "equations or a list. Apply one update at a time, preserving unchanged information. "
        "For competing possibilities eliminate those violating a constraint. Check your result "
        "against the original question with an independent calculation or consistency check. "
        "Keep working concise and finish within the available space."
    )
}
ARMS = {f"{style}{i}": ["frozen",style,i] for style in STYLES for i in range(3)}
ARMS.update({name:[name,"structured",0] for name in ("parent",*TARGETED)})
CONTRASTS = [
    ["structured0","standard0"],["structured_vote","standard_vote"],
    ["standard_vote","standard0"],["structured_vote","structured0"],
    ["aligned","structured0"],["aligned","parent"],["aligned","traces"],["aligned","shuffled"]
]
LIMIT=2048
SETTINGS=dict(dtype="bfloat16", language_model_only=True, enforce_eager=True, max_model_len=4096,
              max_num_batched_tokens=8192, max_num_seqs=48, gpu_memory_utilization=.92,
              enable_prefix_caching=False, enable_chunked_prefill=True, enable_flashinfer_autotune=False,
              seed=281216, worker_extension_cls="math_student_worker.StudentWorker")
DECISIONS = dict(
    unit="One question. Two separate panels, equal numbers per family, no pooling to rescue a failure.",
    comparisons=CONTRASTS,
    primary="Normalized final line exact match with EOS. Length stops and missing answers count wrong. Vote over valid answers, ties by greedy then first sample. No oracle.",
    stats="One-sided exact paired sign test over discordances. Holm at .05 over all eight fresh comparisons. 20000 stratified paired bootstrap draws per comparison, pointwise 95% intervals.",
    fresh="At least 5 percentage points absolute, Holm p <= .05, positive net in >=4/6 families, positive strict-format delta and positive paired net among both parseable.",
    replicated="Fresh gate plus positive net in >=4/10 external families, positive strict and co-parsed effects and Holm p <= .05 across eight max(fresh p, BBH p) tests. Claim limited to these panels.",
    attribution="Aligned must beat all four controls under the replicated rule AND original teacher and student causal tests must pass. No transfer claim if either failed.",
    scope="Vote vs greedy spends extra inference. Prompt effects concern inference only. No general capability or weight promotion from a single panel.",
    bootstrap_seed=28121604)
def check(condition, note="integrity check"):
    if not condition:
        raise ValueError(note)

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def read(path):
    return json.loads(path.read_text())

def save(path,obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_name(path.name+f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)

def seed_for(ident,i):
    return int(hashlib.sha256(f"V28|{ident}|{i}".encode()).hexdigest()[:7],16)

def prompt(row,style):
    return (row["question"]+"\n\n"+STYLES[style]+"\nThe very last line must start with "
            "'Final answer: ' followed by "+FORM[row["form"]]+". Do not use tools.")

def params(ident,i):
    return dict(max_tokens=LIMIT, temperature=0.7 if i else 0.0,
                top_p=0.95 if i else 1.0, seed=seed_for(ident,i))

def model_paths():
    return {"parent":PARENT, **{a:V23/f"{a}.safetensors" for a in TARGETED}}

def verify(study,models=False):
    check(study["decisions"]==DECISIONS and study["arms"]==ARMS and study["engine"]==SETTINGS)
    for f,digest in study["files"].items():
        check(sha(ROOT/f)==digest,f)
    if models:
        for file,digest in study["model"].items():
            check(sha(MODEL/file)==digest,file)
        for arm,path in model_paths().items():
            check(sha(path)==study["adapters"][arm],arm)
