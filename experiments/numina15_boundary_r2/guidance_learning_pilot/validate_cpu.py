import os
os.environ["CUDA_VISIBLE_DEVICES"]=""
import ast
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import torch
import pandas as pd
from transformers import AutoTokenizer
from common import *
from analysis import analyze
from reliance import sequence_logp
from reward import compute_score

for script in D.glob("*.py"):
    ast.parse(script.read_text())
qs=questions()
tok=AutoTokenizer.from_pretrained(CFG["model"],local_files_only=True)
guide=hints() if (D/"freeze.json").exists() else {}
for q in qs:
    for c in CONDITIONS if guide else ("C0",):
        if c!="C0" and (q["id"],c) not in guide: continue
        prompt=tok.apply_chat_template(messages(q,c,guide.get((q["id"],c))),tokenize=False,add_generation_prompt=True)
        n=len(tok.encode(prompt,add_special_tokens=False))
        assert n+4096<=5120
        if c=="C0": assert n==q["prompt_tokens"]
class Toy:
    device="cpu"
    def __call__(self,tokens,use_cache):
        return SimpleNamespace(logits=torch.nn.functional.one_hot((tokens+1)%5,5).float())
toy=Toy()
v=sequence_logp(toy,[4,0],[1,2])
assert abs(v-2*torch.log_softmax(torch.tensor([0.,1.,0.,0.,0.]),0)[1].item())<1e-6
grades=compute_score(["numina15"]*3,[r"\boxed{2}",r"\boxed{3}","unfinished"],["2"]*3,[{"id":"fixture"}]*3)
assert [g["grade"] for g in grades]==["correct","incorrect","unparseable"]
with TemporaryDirectory() as temp:
    folder=Path(temp)
    batch=qs[:3]
    rows=[]; scores=[]
    for i,q in enumerate(batch):
        for k,c in enumerate(CONDITIONS):
            for j in range(8):
                ok=j<(k+i)%5
                grade="correct" if ok else ("unparseable" if j%2 else "incorrect")
                r=dict(id=q["id"],condition=c,sample_index=j,reward=int(ok),grade=grade,
                       finish_reason="length" if j==7 else "stop",output_tokens=10+j)
                rows.append(r)
                if ok and k:
                    scores.append({key:r[key] for key in ("id","condition","sample_index","finish_reason","output_tokens")}|
                                  {"reliance":(j-1)*.02})
    analyze(folder,rows,pd.DataFrame(scores),batch,{(q["id"],c):"fixture" for q in batch for c in CONDITIONS})
    assert len(list((folder/"figures").glob("*")))==8
    summary=pd.read_csv(folder/"condition_summary.csv").set_index("condition")
    assert summary.loc["C0","avg8"]==3/24
    assert len(pd.read_csv(folder/"question_metrics.csv"))==12
print("CPU validation passed; verified sample, prompts, pinned grader, causal score alignment, paired analysis and eight figure files.")
print("Frozen guidance checked:",bool(guide))
import re
from generate_guidance import prompts
from prompt import math_messages
blocks=re.findall(r"### Teacher (?:system|user) prompt\n\n```text\n(.*?)\n```",(D/"revised_protocol.txt").read_text(),re.S)
assert len(blocks)==2
for q in qs:
    actual=prompts(q)
    expected=re.sub(r"\{(question|reference_answer|reference_solution)\}",lambda m:q[{"question":"question","reference_answer":"answer","reference_solution":"solution"}[m[1]]],blocks[1])
    assert actual==[dict(role="system",content=blocks[0]),dict(role="user",content=expected)]
    base=math_messages(q["question"])
    assert messages(q,"C0")==base
    for c in CONDITIONS[1:]:
        assert messages(q,c,"example")==[base[0],dict(role="user",content=q["question"]+"\n\nAdditional guidance:\n\nexample")]
meta=pd.read_csv(D/"archived_failure_metadata.csv")
assert set(meta.id)=={q["id"] for q in qs}
for arm,n in [("initial",8),("rlvr",4)]:
    assert meta[[arm+"_"+k for k in ("correct","incorrect","unparseable")]].sum(axis=1).eq(n).all()
print("Exact revised prompts and all 1,200 archived response memberships verified.")
with TemporaryDirectory() as temp:
    drop=(batch[0]["id"],"P")
    keep=lambda r:(r["id"],r["condition"])!=drop
    guide_fixture={(q["id"],c):"test" for q in batch for c in CONDITIONS if (q["id"],c)!=drop}
    analyze(Path(temp),[r for r in rows if keep(r)],pd.DataFrame([r for r in scores if keep(r)]),batch,guide_fixture)
    table=pd.read_csv(Path(temp)/"condition_summary.csv").set_index("condition")
    assert table.loc["P","questions"]==2 and table.loc["C0","questions"]==3
print("Missing-condition denominator check passed.")
