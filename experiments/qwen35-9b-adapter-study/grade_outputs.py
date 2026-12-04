"""The original source-wrapper policy and isolated functional coding grader."""
import ast
from concurrent.futures import ThreadPoolExecutor
import json
import re
import sys

from sandbox import Sandbox

BOX = Sandbox({"sandbox": {
    "image": "python@sha256:4840d514c583a4d3d8cad3940e68dee6f0f6f3635c12fcd0a3d74c21a5b93a54",
    "timeout_seconds": 20,
}})
FENCE = chr(96) * 3
ALLOW={'math','collections','itertools','functools','typing','heapq','bisect','re','statistics','decimal','fractions','string','datetime','random','cmath','copy','operator','dataclasses','enum','queue','array','calendar'}
FORBID={'open','exec','eval','compile','__import__','getattr','setattr','delattr','globals','locals','vars','breakpoint','input','print','exit','quit'}
def checked(raw,signature):
 blocks=re.findall(r'\x60{3}(?:python|py)?\s*\n(.*?)\x60{3}',raw,re.S|re.I)
 code=(blocks[0] if blocks else raw).strip()+'\n'
 if len(code)>12000:raise ValueError('excess source length')
 tree=ast.parse(code)
 name=re.search(r'\bdef\s+([A-Za-z_]\w*)',signature).group(1)
 if not any(isinstance(n,ast.FunctionDef) and n.name==name for n in tree.body):raise ValueError('missing required function')
 for n in tree.body:
  if not isinstance(n,(ast.Import,ast.ImportFrom,ast.FunctionDef,ast.ClassDef,ast.Assign,ast.AnnAssign)) and not (isinstance(n,ast.Expr) and isinstance(n.value,ast.Constant)):raise ValueError('unexpected top-level statement')
 for n in ast.walk(tree):
  if isinstance(n,ast.Import) and any(a.name.split('.')[0] not in ALLOW for a in n.names):raise ValueError('import not allowed')
  if isinstance(n,ast.ImportFrom) and ((n.module or '').split('.')[0] not in ALLOW or n.level):raise ValueError('import not allowed')
  if isinstance(n,ast.Name) and n.id in FORBID:raise ValueError('restricted name')
  if isinstance(n,ast.Attribute) and n.attr.startswith('__'):raise ValueError('restricted attribute')
 return code
def grade(r,raw):
 try:
  c=checked(raw,r['signature']);res=BOX.validate({'solution.py':c},r['tests'])
  return {'id':r['id'],'passed':bool(res.get('passed')),'raw':raw,'code':c,'receipt':res}
 except Exception as e:return {'id':r['id'],'passed':False,'raw':raw,'error':str(e)[:500]}

def is_demo(node):
    if isinstance(node,ast.Expr) and isinstance(node.value,ast.Call):
        return isinstance(node.value.func,ast.Name) and node.value.func.id=="print"
    if not isinstance(node,ast.If) or node.orelse:
        return False
    check=node.test
    return (isinstance(check,ast.Compare) and len(check.ops)==len(check.comparators)==1 and
            isinstance(check.left,ast.Name) and check.left.id=="__name__" and
            isinstance(check.ops[0],ast.Eq) and isinstance(check.comparators[0],ast.Constant) and
            check.comparators[0].value=="__main__")


def strip_wrappers(raw):
    marker=re.search(r"(?:^|\n)[ \t]*"+FENCE+r"(?:python|py)?[ \t]*\n",raw,re.I)
    code=raw[marker.end():].split(FENCE,1)[0] if marker else raw
    try:
        module=ast.parse(code.strip())
    except SyntaxError:
        return None
    module.body=[node for node in module.body if not is_demo(node)]
    found=ast.unparse(module).strip()
    return found if found else None


def checked_grade(case, program):
    result = grade(case, program)
    receipt = result.get("receipt", {})
    output = receipt.get("output", "")
    if (receipt.get("error") in {"Invalid execution receipt", "No tests"}
            or "Error response from daemon:" in output
            or "Cannot connect to the Docker daemon" in output):
        raise RuntimeError(f"Grader infrastructure failed for {case['id']}")
    return result


def grade_one(pair):
    row, raw = pair
    program = strip_wrappers(raw)
    candidate = {**row, "signature": f"def {row['name']}()"}
    result = checked_grade(candidate, raw if program is None else program)
    return {"id": row["id"], "kind": row["kind"], "passed": result["passed"]}


if __name__ == "__main__":
    payload = json.load(sys.stdin)
    with ThreadPoolExecutor(max_workers=7) as pool:
        verdicts = list(pool.map(grade_one, zip(payload["rows"], payload["outputs"], strict=True)))
    json.dump(verdicts, sys.stdout)
