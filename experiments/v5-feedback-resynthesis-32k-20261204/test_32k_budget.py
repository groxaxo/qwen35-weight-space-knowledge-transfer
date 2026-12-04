"""CPU-only contract tests for the real generation wrapper and 32K plumbing."""
import contextlib,json,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
import torch
import run_pilot as r
from controller import hash_text,hash_obj

class Tokenizer:
    pad_token_id=0
    eos_token_id=2
    def decode(self,ids,skip_special_tokens=True):return "tokens:"+str(len(ids))

class FakeModel:
    generation_config=types.SimpleNamespace(eos_token_id=2)
    def __init__(self,stop=False):self.stop=stop;self.kwargs=[]
    def generate(self,input_ids,attention_mask,**kw):
        self.kwargs.append(kw)
        seq=[7,8,2,0,0] if self.stop else [7]*kw["max_new_tokens"]
        tail=torch.tensor([seq]*input_ids.shape[0],dtype=torch.long)
        return torch.cat([input_ids,tail],dim=1)

class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name);(self.root/"generations").mkdir()
        self.saved=[]
        self.tensor=torch.tensor
        self.fork=torch.random.fork_rng
        def cpu_tensor(*a,**kw):
            if kw.get("device")=="cuda":kw["device"]="cpu"
            return self.tensor(*a,**kw)
        def save(name,obj):
            p=self.root/name
            assert not p.exists(),name
            p.write_text(json.dumps(obj))
            self.saved.append((name,obj))
        self.ctx=contextlib.ExitStack()
        self.ctx.enter_context(patch.object(r,"RUN",self.root))
        self.ctx.enter_context(patch.object(r,"put",save))
        self.ctx.enter_context(patch.object(r.old,"chat",lambda t,p:[3,4,5]))
        self.ctx.enter_context(patch.object(r.torch,"tensor",cpu_tensor))
        self.ctx.enter_context(patch.object(r.torch.cuda,"synchronize",lambda:None))
        self.ctx.enter_context(patch.object(r.torch.random,"fork_rng",lambda devices:self.fork(devices=[])))
    def tearDown(self):
        self.ctx.close();self.tmp.cleanup()
    def item(self,id="budget",attempt=1):
        return {"id":id,"arm":"unit","attempt":attempt,"prompt":"example","seed":123}
    def test_real_generate_receives_32768_and_cap_is_labeled(self):
        m=FakeModel();g=r.generation(m,Tokenizer(),[self.item()])[0]
        self.assertEqual(m.kwargs[0]["max_new_tokens"],32768)
        self.assertEqual(g["output_tokens"],32768)
        self.assertEqual(g["stop_reason"],"token_cap")
        self.assertEqual(len(self.saved),1)
        path=self.root/self.saved[0][0]
        self.assertEqual(json.loads(path.read_text()),g)
    def test_eos_terminates_before_cap(self):
        m=FakeModel(stop=True);g=r.generation(m,Tokenizer(),[self.item()])[0]
        self.assertEqual(m.kwargs[0]["max_new_tokens"],32768)
        self.assertEqual(g["output_tokens"],3)
        self.assertEqual(g["stop_reason"],"eos")
    def test_sampling_keeps_settings_and_restores_rng(self):
        before=torch.random.get_rng_state().clone()
        m=FakeModel(stop=True);r.generation(m,Tokenizer(),[self.item()],sample=True)
        self.assertTrue(torch.equal(before,torch.random.get_rng_state()))
        self.assertEqual(m.kwargs[0]["temperature"],.6)
        self.assertEqual(m.kwargs[0]["top_p"],.95)
        self.assertEqual(m.kwargs[0]["top_k"],20)
    def test_immutable_raw_record_is_not_overwritten(self):
        r.generation(FakeModel(stop=True),Tokenizer(),[self.item()])
        before=(self.root/self.saved[0][0]).read_bytes()
        with self.assertRaises(FileExistsError):
            r.generation(FakeModel(stop=True),Tokenizer(),[self.item()])
        self.assertEqual((self.root/self.saved[0][0]).read_bytes(),before)
    def test_three_attempt_workflow_accepts_98304(self):
        c={"id":"budget","family":"budget","source":"unit","signature":"def f(x)","spec":"Return x.","public":[{"args":"(1,)","expected":"1"},{"args":"(2,)","expected":"2"},{"args":"(3,)","expected":"3"}]}
        calls=[]
        def generate(m,t,items,sample=False):
            item=items[0];calls.append(item)
            raw="bad:"+str(item["attempt"])
            return [{**item,"raw":raw,"raw_sha256":hash_text(raw),"output_tokens":32768}]
        def grade(ct,g):
            rr={"task_id":ct["id"],"suite_sha256":hash_obj(ct["public"]),"candidate_sha256":hash_text(g["raw"]),"attempt":g["attempt"],"passed":False,"pass_count":0,"resource":None,"code_valid":False,"infrastructure":False,"category":"parse_or_policy","checks":[]}
            return {**g,"code":None,"receipt":rr}
        with patch.object(r,"generation",generate),patch.object(r,"ensure_public",grade),patch.object(r,"prompt_with_budget",lambda *a,**kw:"prompt"),patch.object(r,"put",lambda *a:None),patch.object(r,"say",lambda **kw:None):
            results=r.workflow(None,None,[c],"unit")
        self.assertEqual(len(calls),5) # one shared initial + two retries per policy
        for rows in results.values():
            self.assertEqual(len(rows[0]["attempts"]),3)
            self.assertEqual(sum(x["output_tokens"] for x in rows[0]["attempts"]),98304)
    def test_long_valid_source_and_declared_character_guard(self):
        code="def f(x):\n    return x\n#"+("a"*20000)+"\n"
        self.assertGreater(len(code),12000)
        self.assertEqual(r.checked(code,"def f(x)"),code)
        with self.assertRaises(ValueError):
            r.checked("def f(x):\n    return x\n#"+("a"*262144),"def f(x)")
    def test_protocol_caps_are_coherent(self):
        self.assertEqual(r.GENERATION_BUDGET,32768)
        self.assertEqual(r.TOTAL_GENERATION_CAP,98304)
        self.assertEqual(r.P["workflow"]["max_candidates"]*r.GENERATION_BUDGET,r.TOTAL_GENERATION_CAP)
        self.assertEqual(r.P["workflow"]["input_cap"],4096)
        self.assertEqual(r.P["workflow"]["feedback_cap"],768)

if __name__=="__main__":unittest.main()
