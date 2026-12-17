"""Rebuild the missingness and paired-cohort appendix from frozen pilot artifacts."""
import csv
from collections import Counter
from itertools import combinations
import numpy as np
from common import D, CONDITIONS, SEEDS, hints, read

def save(name,rows):
    with (D/name).open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    available=hints()
    manifest=read("guidance_manifest.jsonl")
    rollouts=read("rollouts.jsonl")
    observed={(r["id"],r["condition"]) for r in rollouts}
    meta={r["id"]:r["failure_pattern"] for r in csv.DictReader((D/"archived_failure_metadata.csv").open())}
    expected=set(available)|{(i,"C0") for i in meta}
    assert observed==expected
    missing=[]
    for r in manifest:
        for c in ("P","S","R"):
            if (r["id"],c) in available:continue
            d=r["data"]; f=r["flags"][c]; p=d.get("primitive")
            why=f["reason"]
            if c=="P" and isinstance(p,dict) and "core_concept" not in p:
                why="Teacher supplied gate and mechanism but omitted core_concept."
            elif f["verdict"]=="unavailable" and d.get("notes"):why=d["notes"]
            missing.append(dict(id=r["id"],condition=c,subgroup=meta[r["id"]],verdict=f["verdict"],reason=why,
                            attempts=len(r["history"]),history=" -> ".join(h.get("assessment",{}).get(c,{}).get("verdict","schema error") for h in r["history"]),
                            first_invalid_roles=" ".join(k for k,v in r["history"][0].get("assessment",{}).items() if v["verdict"]=="invalid")))
    save("missing_guidance_audit.csv",missing)
    heading="## Audit of missing guidance and matched completed-error questions"
    out=[heading,"All exclusions below reconcile to the frozen manifest and the actual rollout keys. Reasons describe the saved generation or review decision. Mathematical objections are reviewer judgments. A regeneration replaced the entire triplet, including other roles that had passed on the first attempt.",
         "| Training shard:row | Role | Verdict history | Reason |","|---|---|---|---|"]
    for m in sorted(missing,key=lambda x:(x["condition"],x["id"])):
        out.append("| "+" | ".join([m["id"].split("train:")[1],m["condition"],m["history"],m["reason"].replace("|","\\|")])+" |")
    ids=sorted(i for i in meta if meta[i]=="completed-error dominated" and all((i,c) in observed for c in CONDITIONS))
    blocks={(i,c):sorted([r for r in rollouts if r["id"]==i and r["condition"]==c],key=lambda r:r["seed"]) for i in ids for c in CONDITIONS}
    assert all(tuple(r["seed"] for r in rs)==SEEDS for rs in blocks.values())
    qrows=[]
    for i in ids:
        qrows.append(dict(id=i,**{c:int(sum(r["reward"] for r in blocks[i,c])) for c in CONDITIONS}))
    save("completed_error_common_questions.csv",qrows)
    for c in CONDITIONS:
        rs=[r for i in ids for r in blocks[i,c]]
        mixed=sum(0<sum(r["reward"] for r in blocks[i,c][j:j+4])<4 for i in ids for j in (0,4))
        out.append(f"| {c} | {int(sum(r['reward'] for r in rs))} | {sum(q[c]>0 for q in qrows)} | {sum(r['grade']!='unparseable' for r in rs)} | {sum(r['finish_reason']=='length' for r in rs)} | {mixed} |")
    out+=["","Paired differences in percentage points, second condition minus first. Percentile intervals resample 14 whole questions with replacement, 10,000 times, seed 42. Sparse successes limit precision.","","| Contrast | Avg@8 difference [95% CI] | Pass@8 difference [95% CI] |","|---|---:|---:|"]
    ix=np.random.default_rng(42).integers(len(ids),size=(10000,len(ids)))
    for a,b in combinations(CONDITIONS,2):
        cols=[]
        for fn in (lambda x:x/8,lambda x:int(x>0)):
            d=np.array([100*(fn(q[b])-fn(q[a])) for q in qrows])
            lo,hi=np.percentile(d[ix].mean(axis=1),[2.5,97.5])
            cols.append(f"{d.mean():.2f} [{lo:.2f}, {hi:.2f}]")
        out.append(f"| {b} minus {a} | "+" | ".join(cols)+" |")
    dest=D/"GUIDANCE_LEARNING_PILOT_REPORT.md"
    body=dest.read_text().split("\n"+heading)[0].rstrip()
    dest.write_text(body+"\n\n"+"\n".join(out)+"\n")
if __name__=="__main__":main()
