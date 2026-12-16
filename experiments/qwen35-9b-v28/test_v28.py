import unittest
import random
import re
import itertools
import ast
from collections import defaultdict, Counter
import numpy as np

from design import *
from tasks import fresh,public,fingerprint
from grade import extract,normalize,vote
from generate import batches
from evaluate import exact,holm,paired,decide,grade_one,REGISTRATION
from probe_score import cosine,compare
from consensus import check_policy

class Cases(unittest.TestCase):
    def test_frozen(self):
        study=read(RUN/"protocol.json")
        self.assertEqual(sha(RUN/"protocol.json"),REGISTRATION)
        verify(study)
        qs=read(RUN/"questions.json")
        self.assertEqual(len({fingerprint(r["question"]) for r in qs}),440)
        self.assertTrue(all(set(r)==set(("id","form","question","shard")) for r in qs))
        self.assertEqual(Counter(r["shard"] for r in qs),{0:220,1:220})
        self.assertEqual(set(r["id"] for r in fresh()),{r["id"] for r in qs} & {r["id"] for r in fresh()})
        self.assertTrue(set(r["id"] for r in qs).isdisjoint(r["id"] for r in fresh(28121603,6)))
        self.assertEqual(len(ARMS),10)
        self.assertEqual(study["token_cap"],2048)
        self.assertEqual(study["engine"]["dtype"],"bfloat16")
        self.assertEqual(study["arms"]["aligned"][1],study["arms"]["structured0"][1])

    def test_public_if_source_present(self):
        if not (ROOT/"bbh_source/bbh").is_dir():
            self.skipTest("external BBH checkout not present")
        rows=public(ROOT/"bbh_source")
        self.assertEqual(Counter(x["family"] for x in rows).most_common(1)[0][1],20)
        self.assertEqual(len(set(x["family"] for x in rows)),10)
        self.assertTrue({x["id"] for x in rows}<={r["id"] for r in read(RUN/"questions.json")})

    def test_separate_dev_oracles(self):
        # Recheck the question surface independently, using only an alternate seed.
        for row in fresh(28121603,12):
            q=row["question"]
            if row["family"]=="deduction":
                before=re.findall(r"([A-F]) is before ([A-F])",q)
                apart=re.findall(r"([A-F]) and ([A-F]) are not adjacent",q)
                gaps=re.findall(r"positions of ([A-F]) and ([A-F]) is (\d+)",q)
                valid=[]
                for z in itertools.permutations("ABCDEF"):
                    ranks={c:j for j,c in enumerate(z)}
                    if (all(ranks[x]<ranks[y] for x,y in before)
                        and all(abs(ranks[x]-ranks[y])>1 for x,y in apart)
                        and all(abs(ranks[x]-ranks[y])==int(d) for x,y,d in gaps)):
                        valid.append("".join(z))
                self.assertEqual(valid,[row["answer"]])
            if row["family"]=="trace":
                tree=ast.parse(q.split("\n",1)[1])
                self.assertEqual(len(tree.body),3)
            if row["family"]=="rules":
                initial=re.search(r"(?:only|are) ([A-N], [A-N], [A-N])\.",q)
                self.assertIsNotNone(initial)
                active=set(initial[1].split(", "))
                for _ in range(14):
                    for e in q.split("\n")[-1].split("; "):
                        terms,out=e.split(" -> ")
                        if set(terms.split(" & "))<=active:
                            active.add(out)
                self.assertEqual("".join(sorted(active)),row["answer"])
            if row["family"]=="paths":
                _,end,*blocked=[tuple(map(int,t)) for t in re.findall(r"\((\d+),(\d+)\)",q)]
                layer=Counter({(0,0):1})
                for _ in range(sum(end)):
                    nxt=Counter()
                    for (x,y),count in layer.items():
                        for dest in [(x+1,y),(x,y+1)]:
                            if dest not in blocked:
                                nxt[dest]+=count
                    layer=nxt
                self.assertEqual(str(layer[end]),row["answer"])

    def test_packing(self):
        rows=[{"id":str(i)} for i in range(220)]
        rng=random.Random(6)
        toks={r["id"]:{"standard":range(rng.randint(6,500)),"structured":range(rng.randint(75,700))}
              for r in rows}
        packs=list(batches(rows,toks))
        self.assertEqual(sorted(x for p in packs for x in p),sorted(toks))
        for p in packs:
            self.assertLessEqual(len(p),48)
            self.assertLessEqual(sum(max(map(len,toks[k].values())) for k in p),8192)

class Grade(unittest.TestCase):
    def test_saved_call_policy(self):
        check_policy()

    def test_fail_closed(self):
        for s in ("the answer is 4 or 5","Final answer: 65\nI am unsure","4+5","Final answer: 3.7",""):
            self.assertIsNone(extract(s,"int","stop"))
        self.assertIsNone(extract("Final answer: 9","int","length"))
        self.assertIsNone(extract("9","int","stop",True))
        self.assertIsNone(normalize("yes, no","yesno"))
        self.assertIsNone(normalize("[{}]","brackets"))
        self.assertIsNone(normalize("9"+"0"*10000,"int"))

    def test_good_formats(self):
        self.assertEqual(extract("a\n**Final answer:** $\\boxed{−2,900}$","int","stop",True),"-2900")
        self.assertEqual(extract("Final answer: (+4, -0)","coords","stop"),"4,0")
        for raw,fmt,expected in [("YES.","yesno","yes"),("A, B, C","letters","ABC"),
                                 ("False","bool","false"),("VALID","valid","valid"),
                                 ("o’brien, x","words","o'brien x"),("> } ]","brackets",">}]")]:
            self.assertEqual(normalize(raw,fmt),expected)

    def test_ties_and_missing(self):
        self.assertIsNone(vote([None]*3))
        self.assertEqual(vote(["a","b","c"]),"a")
        self.assertEqual(vote([None,"b","a"]),"b")
        self.assertEqual(vote(["a","b","b"]),"b")
        arms={a:dict(text="Final answer: "+str(i),finish="stop",tokens=10,prompt_tokens=11)
              for a,(_,_,i) in ARMS.items()}
        key=dict(id="dev",family="dev",form="int",answer="2",split="dev")
        rec=grade_one(key,arms)["results"]["standard_vote"]
        self.assertFalse(rec["correct"])
        self.assertEqual(rec["tokens"],30)

class Stats(unittest.TestCase):
    def test_exact(self):
        self.assertEqual(exact(0,0),1)
        self.assertAlmostEqual(exact(8,0),1/256)
        self.assertAlmostEqual(exact(3,1),5/16)
        self.assertTrue(np.allclose(holm([.03,.001,.04,.005]),[.06,.004,.06,.015]))

    def test_paired(self):
        cases=[dict(family=str(i%6),results=dict(a=dict(correct=True,strict_correct=True,answer="3"),
                                                 b=dict(correct=False,strict_correct=False,answer=None))) for i in range(24)]
        p=paired(cases,"a","b",np.random.default_rng(2))
        self.assertEqual((p["wins"],p["losses"],p["both_parsed_net"],p["families_up"]),(24,0,0,6))
        self.assertEqual(p["ci95_pp"],[100.,100.])

    def test_gates(self):
        def mocks():
            return [dict(candidate=a,reference=b,delta_pp=8,p=.0001,strict_net=2,both_parsed_net=3,families_up=5)
                    for a,b in CONTRASTS]
        a,b=mocks(),mocks()
        a[1]["delta_pp"]=4
        a[2]["both_parsed_net"]=0
        a[3]["families_up"]=3
        b[4]["p"]=.15
        b[5]["strict_net"]=0
        decide(a,b)
        self.assertEqual([x["replicated"] for x in b],[True,False,False,False,False,False,True,True])

    def test_activation(self):
        x=np.array([[1.,2.],[0.,0.]])
        self.assertTrue(np.allclose(cosine(x,-x),[-1,0]))
        self.assertEqual(compare(np.array([1.,1.]),np.array([[0,1],[1,0]]))["lower_adjusted"],1)

if __name__=="__main__":
    unittest.main()
