import itertools, unittest, tempfile
from pathlib import Path
from adaptive import check_policy, execute, decision, record, route, gate, vote, POLICIES
from study import calibrate, metrics, summary, prepare, archive, SEED, STYLES
from tasks import fresh, FRESH_SEED

def r(a, n=100, strict=True):
    return dict(answer=a,strict_answer=a if strict else None,tokens=n,prompts=20)

class TestAdaptive(unittest.TestCase):
    def test_original(self): check_policy()
    def test_full_and_conditional_exhaustive(self):
        for answers in itertools.product([None,"A","B","C"],repeat=3):
            draws=[r(a) for a in answers]
            full, used=execute("fixed3",draws.__getitem__,0)
            cond, calls=execute("conditional3",draws.__getitem__,0)
            self.assertEqual(full,vote(answers))
            self.assertEqual(cond,full); self.assertEqual(len(used),3)
            self.assertIn(len(calls),(2,3))
    def test_all_policies_no_future_access(self):
        for policy in POLICIES:
            for answers in itertools.product([None,"A","B"],repeat=3):
                called=[]
                def get(i):
                    self.assertEqual(i,len(called)); called.append(i); return r(answers[i])
                a,rs=execute(policy,get,128)
                self.assertEqual(called,list(range(len(rs))))
                self.assertIsNone(route(policy,rs,128))
                if policy=="retry_parseable": self.assertEqual(a,next((x for x in answers if x is not None),None))
    def test_skip_second(self):
        a,rs=execute("adaptive",lambda i:r("A" if i==0 else "B"),128)
        self.assertEqual((a,len(rs)),("A",1))
    def test_gate_requires_strict_short_completed(self):
        for x in (r(None),r("A",129),r("A",strict=False),r("A",0)):
            self.assertFalse(gate(x,128))
        self.assertTrue(gate(r("A",128),128))
        self.assertIsNone(record("Final answer: 2","int","length",2048,20)["answer"])
    def test_disagreement_and_invalid(self):
        for draws,ans,n in [([r("A",900),r("B"),r("B")],"B",3),
                            ([r(None),r("B"),r("C")],"B",2),
                            ([r(None),r(None),r("C")],"C",3)]:
            a,rs=execute("adaptive",draws.__getitem__,128)
            self.assertEqual((a,len(rs)),(ans,n))
    def test_extra_draw_rejected(self):
        with self.assertRaises(ValueError):
            decision("adaptive",[r("A"),r("A")],128)
    def test_live_batch_filters_real_calls(self):
        from benchmark import run_batch
        from types import SimpleNamespace
        class Engine:
            def __init__(self): self.calls=[]
            def generate(self,inputs,settings,use_tqdm):
                self.calls.append([x["prompt_token_ids"][0] for x in inputs])
                out=[]
                for x in inputs:
                    ids=x["prompt_token_ids"]
                    # First question short and valid; second incomplete then valid.
                    complete=ids[0]==1 or len(self.calls)>1
                    o=SimpleNamespace(text="Final answer: 2",finish_reason="stop" if complete else "length",
                                      token_ids=[0]*(5 if complete else 2048))
                    out.append(SimpleNamespace(prompt_token_ids=ids,outputs=[o]))
                return out
        e=Engine()
        s=run_batch(e,lambda **k:k,[dict(id="a",form="int"),dict(id="b",form="int")],
                    {"a":[1],"b":[2]},"structured","adaptive",128)
        self.assertEqual(e.calls,[[1,2],[2]])
        self.assertEqual([len(x["attempts"]) for x in s["rows"]],[1,2])
    def test_fresh_disjoint(self):
        new=fresh(SEED); old=fresh(FRESH_SEED)
        self.assertEqual(len(new),240)
        self.assertFalse({x["id"] for x in new}&{x["id"] for x in old})
        self.assertEqual(new,fresh(SEED))
    def test_calibration_replay(self):
        from adaptive import BASE
        p=BASE/"run/scored.json"
        rows=archive(p)
        c=calibrate(rows)
        self.assertEqual({s:c[s]["threshold"] for s in STYLES},{"standard":512,"structured":768})
        subset=[x for x in rows if x["split"]=="fresh"]
        for style,correct,tokens in (("standard",151,825529),("structured",166,824352)):
            r0=summary(metrics(subset,"conditional3",0,style))
            self.assertEqual((r0["correct"],r0["tokens"]),(correct,tokens))

if __name__=="__main__": unittest.main()
