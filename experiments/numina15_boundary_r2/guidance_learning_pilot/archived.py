import gzip
import csv
from collections import Counter,defaultdict
from common import *

def main():
    qs=questions()
    ids={q["id"] for q in qs}
    with gzip.open(E/"posthoc/rlvr_failure_types/response_features.csv.gz","rt") as f:
        features=[r for r in csv.DictReader(f) if r["qid"] in ids]
    byfile=defaultdict(dict)
    for r in features:
        byfile[r["file"]][int(r["line"])]=r
    observations=defaultdict(list)
    for path,lines in byfile.items():
        with (E/path).open() as f:
            for n,l in enumerate(f,1):
                if n not in lines: continue
                feat=lines[n]; raw=json.loads(l)
                initial=feat["arm"]=="Initial K8"
                assert raw["id" if initial else "question_id"]==feat["qid"]
                observations[feat["qid"],initial].append(dict(source_file=path,line=n,grade=feat["grade"],
                    step=None if initial else raw["step"],text=raw["text" if initial else "output"],
                    tokens=int(float(feat["native_tokens"] if initial else feat["estimated_tokens"])),
                    finish_reason=raw.get("finish_reason"),terminal_box=feat["terminal_box"]=="True"))
    summary=[]; evidence=[]
    for q in qs:
        row=dict(id=q["id"])
        for initial in (True,False):
            rs=observations[q["id"],initial]
            assert len(rs)==(8 if initial else 4)
            prefix="initial" if initial else "rlvr"
            for r in rs:evidence.append(dict(id=q["id"],arm=prefix,**r))
            counts=Counter(r["grade"] for r in rs)
            completed=sum(r["finish_reason"]=="stop" and r["grade"]=="incorrect" and r["terminal_box"] for r in rs)
            incomplete=sum(r["finish_reason"]=="length" and not r["terminal_box"] for r in rs)
            if initial:
                row["failure_pattern"]=("completed-error dominated" if completed>=5 else "incompletion dominated" if incomplete>=5 else "mixed or uncertain")
            else:
                steps={r["step"] for r in rs}; assert len(steps)==1
                row["rlvr_step"]=steps.pop()
                row["rlvr_reward_group"]=["all-zero","mixed","all-one"][0 if counts["correct"]==0 else 2 if counts["correct"]==4 else 1]
            for g in ["correct","incorrect","unparseable"]:row[prefix+"_"+g]=counts[g]
            row[prefix+"_identifiable_answer"]=len(rs)-counts["unparseable"]
            row[prefix+"_lengths"]=json.dumps([r["tokens"] for r in rs])
            row[prefix+"_near_cap"]=sum(r["tokens"]>=4055 for r in rs)
            row[prefix+"_length_source"]="native" if initial else "retokenized estimate"
            row[prefix+"_finish_counts"]=json.dumps(Counter(r["finish_reason"] or "unavailable" for r in rs))
        summary.append(row)
    write("archived_responses.jsonl",evidence)
    with (D/"archived_failure_metadata.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=summary[0]);w.writeheader();w.writerows(summary)
    print(Counter(r["failure_pattern"] for r in summary))

if __name__=="__main__":main()
