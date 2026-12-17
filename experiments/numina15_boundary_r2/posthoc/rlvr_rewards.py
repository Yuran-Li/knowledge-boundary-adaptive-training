"""Join saved Initial K8 and on-policy GRPO K4 records. No model or grader is loaded."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parent
EXP = OUT.parent
RUN = EXP / "runs/rlvr_pilot"
APPROVED = "401e52ccb32a250fe8f450505aa1cb8444fc99902cdfda9950ae642a0b802f4b"


def read(path):
    with path.open() as f:
        yield from map(json.loads, f)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(name, rows):
    with (OUT / name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    manifest = EXP / "manifests/training.jsonl"
    assert digest(manifest) == APPROVED
    frozen = {r["id"]: r for r in read(manifest)}
    provenance = {r["id"]: r for r in read(EXP / "results/selected_k8_provenance.jsonl")}
    seeds = json.loads((EXP / "configs/protocol.json").read_text())["seeds"]
    assert len(frozen) == len(provenance) == 2000 and frozen.keys() == provenance.keys()
    shards = defaultdict(dict)
    for q, r in provenance.items():
        shards[r["raw_file"], r["grade_file"]][q] = r
    initial = defaultdict(dict)
    for (raw, grade), receipts in shards.items():
        assert {r["raw_sha256"] for r in receipts.values()} == {digest(EXP / raw)}
        assert {r["grade_sha256"] for r in receipts.values()} == {digest(EXP / grade)}
        for a, b in zip(read(EXP / raw), read(EXP / grade), strict=True):
            q = a["id"]
            if q not in receipts: continue
            assert all(a[k] == b[k] for k in ("id","seed","signature","finish_reason","output_tokens"))
            assert a["signature"] == frozen[q]["k8_signature"] and a["prompt_sha256"] == receipts[q]["prompt_sha256"]
            assert b["score"] in (0,1) and a["seed"] not in initial[q]
            initial[q][a["seed"]] = int(b["score"])
    for q, r in frozen.items():
        assert set(initial[q]) == set(seeds) and sum(initial[q].values()) == r["k8_correct"]

    with (RUN / "training_groups.csv").open() as f:
        ledger = {r["id"]:r for r in csv.DictReader(f)}
    assert frozen.keys() == ledger.keys()
    files = list((RUN / "rollouts").glob("*.jsonl"))
    assert {p.name for p in files} == {f"{s}.jsonl" for s in range(1,126)}
    metrics = {r["step"]:r for r in read(RUN / "step_metrics.jsonl")}
    rows = []
    seen = set()
    statuses = Counter()
    step_rows = []
    for step in range(1,126):
        path = RUN / "rollouts" / f"{step}.jsonl"
        groups = defaultdict(list)
        for line, r in enumerate(read(path), start=1):
            q = r["question_id"]
            assert r.keys() == {"step","question_id","input","output","gts","score","grade"}
            assert r["step"] == step and r["gts"] == frozen[q]["answer"]
            assert r["input"].strip() and r["output"].strip() and r["grade"] in {"correct","incorrect","unparseable"}
            assert r["score"] in (0.,1.) and r["score"] == int(r["grade"]=="correct")
            groups[q].append((line, r))
            statuses[r["grade"]] += 1
        assert len(groups) == 16 and not seen.intersection(groups)
        seen.update(groups)
        sums = []
        for q, group in groups.items():
            assert len(group) == 4 and len({r["input"] for _,r in group}) == 1
            outcomes = [int(r["score"]) for _,r in group]
            n = sum(outcomes)
            sums.append(n)
            k8 = frozen[q]["k8_correct"]
            entry = ledger[q]
            assert (int(entry["step"]),int(entry["initial_k8"]),int(entry["rlvr_correct"]),entry["mixed"]) == (step,k8,n,str(0<n<4))
            counts = Counter(r["grade"] for _,r in group)
            rows.append(dict(question_id=q,source=frozen[q]["source"],step=step,initial_k8=k8,
                initial_rewards=" ".join(str(initial[q][s]) for s in seeds),k4_successes=n,
                k4_rewards=" ".join(map(str,outcomes)),k4_grades=" ".join(r["grade"] for _,r in group),
                incorrect=counts["incorrect"],unparseable=counts["unparseable"],mixed=int(0<n<4),
                k4_file=str(path.relative_to(EXP)),k4_lines=" ".join(str(i) for i,_ in group),
                k8_raw=provenance[q]["raw_file"],k8_grades=provenance[q]["grade_file"]))
        assert abs(sum(sums)/64 - metrics[step]["critic/score/mean"]) < 1.e-6
        step_rows.append(dict(step=step,reward_mean=sum(sums)/64,mixed=sum(0<n<4 for n in sums),
            all_zero=sums.count(0),all_one=sums.count(4),cap_rate=metrics[step]["response_length/clip_ratio"],
            entropy=metrics[step]["actor/entropy"],gradient_norm=metrics[step]["actor/grad_norm"]))
    assert seen == frozen.keys() and len(rows) == 2000
    audit = json.loads((RUN/"training_audit.json").read_text())
    assert statuses == audit["training_grader_status_counts"]
    assert Counter(r["k4_successes"] for r in rows) == {int(k):v for k,v in audit["group_histogram"].items()}
    save("rlvr_k8_k4_questions.csv", rows)
    save("rlvr_reward_by_step.csv", step_rows)

    summary=[]
    for label,part in [(str(k),[r for r in rows if r["initial_k8"]==k]) for k in range(9)] + [
            ("partial 1-7",[r for r in rows if 0<r["initial_k8"]<8]),("all",rows)]:
        freq=Counter(r["k4_successes"] for r in part)
        total=len(part)
        mixed=sum(freq[k] for k in (1,2,3))
        hits=sum(r["k4_successes"] for r in part)
        summary.append(dict(initial_k8=label,n=total,**{f"k4_{k}":freq[k] for k in range(5)},
             mixed=mixed,mixed_fraction=mixed/total,positive_rewards=hits,positive_fraction=hits/(4*total),
             incorrect=sum(r["incorrect"] for r in part),unparseable=sum(r["unparseable"] for r in part)))
    save("rlvr_k8_k4_distribution.csv",summary)
    print(json.dumps(dict(k8_seed_order=seeds,shard_pairs=len(shards),groups=len(rows),grades=statuses,summary=summary),indent=1))


if __name__ == "__main__":
    main()
