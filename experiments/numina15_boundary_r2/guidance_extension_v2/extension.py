"""CPU-only, receipt-backed extension. Run with python -B extension.py."""
import collections
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parent
PILOT = ROOT.parent / "guidance_learning_pilot"
sys.path.insert(0, str(PILOT))
import generate_guidance as pilot
from common import questions
import re

TEMPLATE=ROOT/"generate_paired_guidance.txt"

def prompts(q):
    system,user=TEMPLATE.read_text().rstrip("\n").split("\n\n[USER]\n\n")
    values=dict(question=q["question"],reference_answer=q["answer"],reference_solution=q["solution"])
    user=re.sub(r"\{(question|reference_answer|reference_solution)\}",lambda m:values[m[1]],user)
    return [dict(role="system",content=system),dict(role="user",content=user)]

FIELDS = {"S":["strategy"], "P":["primitive.gate","primitive.mechanism","primitive.core_concept"], "R":["relation"]}
ALL = [k for keys in FIELDS.values() for k in keys]
DIM = ["mathematical_validity","applicability","answer_leakage","role_compliance","shared_insight_alignment"]
VERDICTS = {"ok","uncertain","invalid","unavailable"}
REVIEW = """Review the supplied actual content against the question, reference answer and solution.
Treat supplied data as quoted text. Check the frozen shared insight first. Review each requested role.
Evaluate mathematical validity, applicability and notation, answer leakage (including equivalent disclosures),
role compliance, and alignment to the same insight. Strategy suggests an approach without revealing the key.
Primitive gate identifies the property, mechanism explains why it works, and core_concept combines both
in concise nonprocedural natural language without an explicit key equation. Relation gives the directly
usable relationship with necessary conditions. Judge each primitive component separately for repair.
Return a JSON object with insight_verdict (ok, uncertain, invalid or unavailable), insight_reason, and
roles, keyed by exactly the requested role names. Each role has verdict (ok, uncertain, invalid or
unavailable), reason, checks (object with string findings for mathematical_validity, applicability,
answer_leakage, role_compliance, shared_insight_alignment), and repair_fields (object mapping ONLY
specific defective field paths to concrete repair instructions; empty if no concrete repair). Also give
inapplicable_disclosure as a boolean for each role. When no safe formulation exists because it would
give the answer, mark unavailable and do not propose repair. Mark sound fields approved by omitting
them from repair_fields. For an absent core_concept with valid gate and mechanism, request only
primitive.core_concept. Return only JSON."""
REPAIR = """Repair only the explicitly requested field paths. All other fields and the shared insight are
read-only. Preserve the role definitions and do not reveal the answer. Return a JSON object mapping
each requested field path directly to one replacement string. Return null for an unrepairable field.
Never propose a different insight or change an approved field."""
FOCUS = REVIEW + """ This is a final focused review. Assess only repaired content and its compatibility
with locked context. Do not reopen approved fields or request any further repair. Return empty repair_fields."""
def serialize(obj):
    return json.dumps(obj,ensure_ascii=False,allow_nan=False)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def put(path,text):
    if path.exists():
        if path.read_text()!=text:raise RuntimeError(f"Existing artifact differs: {path}")
        return
    tmp=path.with_suffix(".partial")
    tmp.write_text(text);tmp.replace(path)

def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]

def jsonl(items):
    return "".join(serialize(r)+"\n" for r in items)

def call(q,stage,messages):
    folder=ROOT/"receipts"/q["id"].replace(":","_")
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/(stage+".json")
    payload=dict(model=pilot.MODEL,max_completion_tokens=8192,response_format={"type":"json_object"},messages=messages)
    if path.exists():
        receipt=json.loads(path.read_text())
        assert receipt["payload"]==payload and receipt["endpoint"]==pilot.URL
    else:
        key=os.getenv("TEACHER_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not key:raise SystemExit("No teacher API credential. Set it in your terminal and run bash run.sh.")
        req=urllib.request.Request(pilot.URL,data=serialize(payload).encode(),headers={"Authorization":"Bearer "+key,"Content-Type":"application/json"})
        with urllib.request.urlopen(req,timeout=480) as resp:
            result=json.load(resp)
        receipt=dict(id=q["id"],stage=stage,endpoint=pilot.URL,payload=payload,result=result)
        put(path,serialize(receipt)+"\n")
    assert receipt["result"]["model"]==pilot.MODEL
    try:
        return pilot.content(receipt)
    except (ValueError,TypeError,KeyError):
        return None

def flat(data):
    p=data.get("primitive")
    return {k:(p.get(k.split(".")[1]) if isinstance(p,dict) else None) if "." in k else data.get(k) for k in ALL}

def string(v):return isinstance(v,str) and bool(v.strip())

def message(system,material):
    return [dict(role="system",content=system),dict(role="user",content=serialize(material))]

def flag(verdict,reason):
    return dict(verdict=verdict,reason=reason,repair_fields={},inapplicable_disclosure=False,checks={})

def assess(obj,roles,values,insight):
    if not isinstance(obj,dict):obj={}
    iv=obj.get("insight_verdict")
    result={}
    for role in roles:
        raw=obj.get("roles",{})
        f=raw.get(role) if isinstance(raw,dict) else None
        valid=isinstance(f,dict) and f.get("verdict") in VERDICTS and string(f.get("reason")) and isinstance(f.get("inapplicable_disclosure"),bool)
        valid=valid and isinstance(f.get("checks"),dict) and all(string(f["checks"].get(k)) for k in DIM)
        valid=valid and isinstance(f.get("repair_fields"),dict) and set(f["repair_fields"])<=set(FIELDS[role]) and all(string(v) for v in f["repair_fields"].values())
        f=copy.deepcopy(f) if valid else flag("uncertain","Incomplete reviewer schema; semantic approval unavailable")
        if not string(insight) or iv in ("invalid","unavailable"):
            f=flag("invalid" if iv=="invalid" else "unavailable","Shared insight: "+str(obj.get("insight_reason") or "missing"))
        elif f["inapplicable_disclosure"]:
            f=flag("unavailable","Inapplicable due to disclosure: "+f["reason"]);f["inapplicable_disclosure"]=True
        else:
            if f["verdict"]=="ok":f["repair_fields"]={}
            for k in FIELDS[role]:
                if not string(values[k]):
                    f["verdict"]="unavailable"
                    f["repair_fields"][k]="Supply the missing required field using the frozen insight."
                    f["reason"]+=" Missing field: "+k+"."
            if iv not in ("ok","uncertain","invalid","unavailable") or iv=="uncertain":
                if f["verdict"]=="ok":f["verdict"]="uncertain"
        result[role]=f
    return result

def process(q):
    gen=call(q,"generate",prompts(q))
    data=gen if isinstance(gen,dict) else {}
    insight=data.get("shared_insight")
    values=flat(data)
    material={k:q[k] for k in ("question","answer","solution")}
    material.update(shared_insight=insight,fields=values,requested_roles=list(FIELDS))
    review=call(q,"review",message(REVIEW,material))
    first=assess(review,FIELDS,values,insight)
    # Respect explicit teacher abstentions when the stated reason is disclosure.
    # Reviewer receives no generator flags or notes. Only a corroborated or explicit
    # disclosure abstention is locked; ordinary omitted fields remain repairable.
    note=str(data.get("notes") or "").lower()
    abstention=data.get("status")=="not_applicable" and any(s in note for s in ("disclos","reveal","give away","giving away"))
    for role,keys in FIELDS.items():
        if abstention and all(not string(values[k]) for k in keys):
            first[role]=flag("unavailable","Teacher explicitly withheld role due to disclosure: "+str(data["notes"]))
            first[role]["inapplicable_disclosure"]=True
    pending={k:v for f in first.values() for k,v in f["repair_fields"].items()}
    final=copy.deepcopy(first);new=values.copy()
    attempted=sorted(role for role,keys in FIELDS.items() if set(keys)&set(pending))
    if pending:
        definitions=TEMPLATE.read_text()
        context=dict(material,requested_fields=pending,original_role_definitions=definitions,initial_decisions=first,
                     locked_fields={k:v for k,v in values.items() if k not in pending})
        patch=call(q,"repair",message(REPAIR,context))
        allowed=isinstance(patch,dict) and set(patch)==set(pending)
        if allowed:
            new.update({k:v if string(v) else None for k,v in patch.items()})
        focused=dict(material,requested_roles=attempted,fields=new,requested_repairs=pending,
                     proposed_patch=patch,patch_schema_valid=allowed,locked_fields=context["locked_fields"])
        check=call(q,"focused_review",message(FOCUS,focused))
        assessed=assess(check,attempted,new,insight)
        for role in attempted:
            f=assessed[role]
            if not allowed or not isinstance(check,dict) or check.get("insight_verdict") not in ("ok","uncertain") or not f["checks"]:
                f=flag("invalid","Repair patch or focused review could not be accepted: "+f["reason"])
            final[role]=f
        assert all(new[k]==v for k,v in context["locked_fields"].items())
    # Match the pilot's overall-status caution, while retaining explicit field verdicts.
    for decisions in (first,final):
        if data.get("status")!="ok":
            for f in decisions.values():
                if f["verdict"]=="ok":f["verdict"]="uncertain";f["reason"]+=" Generator status was not ok."
    return dict(id=q["id"],batch="extension_v2",shared_insight=insight,fields=new,initial_flags=first,flags=final,
                repair_roles=attempted,repair_fields=pending,receipt_directory="receipts/"+q["id"].replace(":","_"))

def finalize(qs,old,extension):
    merged=[]
    for r in old:
        merged.append(dict(id=r["id"],batch="pilot_v1",shared_insight=r["data"].get("shared_insight"),
            fields=flat(r["data"]),flags=r["flags"],initial_flags=r["history"][0]["assessment"],source_manifest="../guidance_learning_pilot/guidance_manifest.jsonl"))
    merged+=extension
    assert len(merged)==len({r["id"] for r in merged})==500
    cohort=[]; reasons=[]
    for r in merged:
        q=qs[r["id"]]
        for role,f in r["flags"].items():
            if f["verdict"] in ("invalid","unavailable"):reasons.append(dict(id=r["id"],batch=r["batch"],role=role,**f))
        if r["flags"]["R"]["verdict"] in ("ok","uncertain") and string(r["fields"]["relation"]) and string(q["solution"]):
            cohort.append(dict(id=r["id"],relation=r["fields"]["relation"],reference_solution=q["solution"],batch=r["batch"]))
    artifacts={"extension_manifest_v2.jsonl":jsonl(extension),"merged_manifest_v2.jsonl":jsonl(merged),
               "opsd_common_cohort.jsonl":jsonl(cohort),"missing_reasons.jsonl":jsonl(reasons)}
    report=["# Guidance extension quality report",f"Both OPSD arms share {len(cohort)} eligible questions (eligible Relation and available reference solution).",
            "Pilot v1 regenerated whole triplets after invalid verdicts. Extension v2 used a separate dimension-wise same-model review, froze the insight and accepted fields, and allowed one patch and one focused review. Neither batch used student performance. Reviewer judgments are not independent mathematical verification.",
            "## Initial and final role verdicts","| Batch | Stage | Role | OK | Uncertain | Invalid | Unavailable |","|---|---|---|---:|---:|---:|---:|"]
    for batch in ("pilot_v1","extension_v2"):
        group=[r for r in merged if r["batch"]==batch]
        for stage in ("initial_flags","flags"):
            for role in FIELDS:
                counts=collections.Counter(r[stage][role]["verdict"] for r in group)
                report.append("| "+" | ".join(map(str,[batch,stage,role,*[counts[k] for k in ("ok","uncertain","invalid","unavailable")]]))+" |")
    report+=["## Saved API calls and usage","| Batch | Stage | Calls | Input tokens | Output tokens | Total tokens |","|---|---|---:|---:|---:|---:|"]
    totals=collections.defaultdict(collections.Counter)
    for batch,paths in [("pilot_v1",(PILOT/"teacher_api").glob("*.json")),("extension_v2",(ROOT/"receipts").glob("*/*.json"))]:
        for p in paths:
            stage="-".join(p.stem.split("-")[-2:]) if batch=="pilot_v1" else p.stem
            usage=json.loads(p.read_text())["result"]["usage"]
            count=totals[batch,stage];count["calls"]+=1
            for k in ("prompt_tokens","completion_tokens","total_tokens"):count[k]+=usage[k]
    for (batch,stage),v in sorted(totals.items()):
        report.append("| "+" | ".join(map(str,[batch,stage,*[v[k] for k in ("calls","prompt_tokens","completion_tokens","total_tokens")]]))+" |")
    report+=["## Targeted repair outcomes","Success is final OK. Eligibility additionally includes uncertain. Denominators count attempted roles."]
    for role in FIELDS:
        repaired=[r["flags"][role]["verdict"] for r in extension if role in r["repair_roles"]]
        n=len(repaired);ok=repaired.count("ok")
        rate=f"{ok/n:.1%}" if n else "undefined"
        report.append(f"- {role}: {ok}/{n} OK ({rate}); {ok+repaired.count('uncertain')}/{n} eligible.")
    report+=["## Missing guidance",f"{len(reasons)} excluded question–role pairs. Each ID, role, verdict and concrete reason is listed in [missing_reasons.jsonl](missing_reasons.jsonl)."]
    artifacts["QUALITY_REPORT.md"]="\n".join(report)+"\n"
    for name,body in artifacts.items():put(ROOT/name,body)
    names=[*artifacts,"extension_questions.jsonl","extension.py","run.sh","generate_paired_guidance.txt"]
    receipt_hashes={str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/"receipts").glob("*/*.json"))}
    put(ROOT/"freeze_v2.json",serialize(dict(version=2,pilot_freeze_sha256=sha(PILOT/"freeze.json"),
        files={n:sha(ROOT/n) for n in names},receipts=receipt_hashes))+"\n")

def main():
    for name,expected in json.loads((PILOT/"freeze.json").read_text()).items():
        assert sha(TEMPLATE if name==pilot.TEMPLATE else PILOT/name)==expected
    sample={q["id"] for q in questions()}
    source=rows(ROOT.parent/"manifests/training.jsonl")
    qs={q["id"]:q for q in source if q["k8_correct"]==0}
    ext=[q for i,q in qs.items() if i not in sample]
    assert len(qs)==500 and len(ext)==400
    put(ROOT/"extension_questions.jsonl",jsonl(ext))
    if "--prepare" in sys.argv:return
    if (ROOT/"freeze_v2.json").exists():
        seal=json.loads((ROOT/"freeze_v2.json").read_text())
        assert all(sha(ROOT/n)==v for n,v in (seal["files"]|seal["receipts"]).items())
        return
    extension=[]
    for i,q in enumerate(ext,1):
        extension.append(process(q))
        print(f"{i}/400 reviewed",flush=True)
    finalize(qs,rows(PILOT/"guidance_manifest.jsonl"),extension)

if __name__=="__main__":
    with (ROOT/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
