"""Build a paired Validation-only report from completed single-arm outputs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ARM = Path(__file__).resolve().parent
EXP = ARM.parent
MODELS = ["Initial","SFT","RLVR","SFT + KL"]


def records(path):
    with path.open() as f:
        yield from map(json.loads,f)


def validation(path):
    rows=[]
    for r in records(path):
        if r["split"]!="Val": continue
        g=r["grading_details"]
        rows.append(dict(id=r["problem_id"],sample=r["sample_index"],seed=r["seed"],prompt=r["prompt_sha256"],
                         grader=g["grader_version"],correct=r["is_correct"],parsed=g["pred_parsed"] is True,
                         span=bool(g["answer_span"]),tokens=r["output_tokens"],capped=r["finish_reason"]=="length"))
    df=pd.DataFrame(rows).set_index(["id","sample"]).sort_index()
    assert len(df)==3200 and df.index.is_unique and df.index.get_level_values("id").nunique()==100
    assert all(df.seed==42+df.index.get_level_values("sample"))
    return df


def estimate(values):
    values=np.asarray(values,dtype=float)
    mean=values.mean()*100
    draws=np.random.default_rng(42).choice(values,size=(10000,len(values))).mean(axis=1)
    lower,upper=np.quantile(draws,[.025,.975])*100
    return f"{mean:+.2f} [{lower:+.2f}, {upper:+.2f}]"


def fraction(hit):
    return f"{int(hit.sum())}/{len(hit)} ({hit.mean():.1%})" if len(hit) else "0/0 (undefined)"


def read_arms(paths):
    strata=pd.read_csv(EXP.parents[1]/"results/section1_qwen_split_integration_v1/k32_questions.csv")
    q=strata[strata.split=="Val"].set_index("problem_id")[["stratum"]].sort_index()
    ref=validation(paths["Initial"])
    diag=[]
    for name,path in paths.items():
        d=ref if name=="Initial" else validation(path)
        assert d[["seed","prompt","grader"]].equals(ref[["seed","prompt","grader"]])
        assert d.correct.isna().equals(ref.correct.isna())
        known=d[d.correct.notna()]
        assert len(known)==2816 and set(known.index.get_level_values("id"))==set(q.index[q.stratum!="unknown"])
        q[name]=known.correct.astype(float).groupby(level="id").mean()
        diag.append(dict(model=name,p25=d.tokens.quantile(.25),median=d.tokens.median(),p75=d.tokens.quantile(.75),
                         mean=d.tokens.mean(),cap=d.capped.mean(),span=known.span.mean(),parsed=known.parsed.mean(),
                         conditional=known[known.parsed].correct.mean()))
    return q,pd.DataFrame(diag)


def baseline_paths():
    return dict(Initial=EXP/"evaluation/Initial/initial_dev/grades.jsonl",SFT=EXP/"evaluation/sft/k32/grades.jsonl",
                RLVR=EXP/"evaluation/rlvr/k32/grades.jsonl")


def main():
    select=json.loads((ARM/"selection.json").read_text())
    step=select["selected"]
    paths=baseline_paths()
    kl=MODELS[-1]
    paths[kl]=ARM/f"evaluation/{step}/val32/grades.jsonl"
    q,d=read_arms(paths)
    q.to_csv(ARM/"validation_questions.csv")
    d.to_csv(ARM/"validation_behavior.csv",index=False)
    q=q[q.stratum!="unknown"]
    high=q[q.stratum=="high"]
    zero=q[q.stratum=="zero"]
    rescue_diff=(zero[kl]>0).astype(int)-(zero.SFT>0).astype(int)
    high_diff=high[kl]-high.SFT
    lines=["# Controlled SFT with forward KL at 0.1","",
           f"Relative to standard SFT, KL changed individual-draw accuracy by **{estimate(q[kl]-q.SFT)} pp** overall and **{estimate(high_diff)} pp** on historically high-solvability questions. Its change in the historical-zero K32 rescue rate was **{estimate(rescue_diff)} pp**. Brackets give 95% paired question-bootstrap intervals.","",
           "## Checkpoint selection","",
           "The original selection protocol scores four draws (seeds 142–145) at steps 63 and 125 on 100 Validation questions, 88 gradeable. A tie selects the earlier step. The comparison uses 32 separate draws per question (seeds 42–73) from the selected checkpoints. The same Validation questions enter selection and comparison. Uncertainty conditions on the selected checkpoints and the single training seed.","",
           "| Arm | Step 63 | Step 125 | Selected step |","|---|---:|---:|---:|"]
    for name in MODELS[1:]:
        x=select if name==kl else json.loads((EXP/f"results/{name.lower()}_selection.json").read_text())
        lines.append(f"| {name} | {x['scores']['63']:.1%} | {x['scores']['125']:.1%} | {x.get('selected',x.get('selected_step'))} |")
    lines+=["","## Independent reasoning","",
            "Each gradeable question contributes 32 paired draws. The confidence intervals resample whole questions 10,000 times. The historical zero, partial and high regions correspond to 0, 1–15 and 16–32 correct draws. Initial scores below come from the paired rerun. The held-out grader is the frozen boxed-reference-v3 evaluator.","",
            "| Region | Questions | Initial | SFT | RLVR | SFT + KL | KL − SFT, pp [95% CI] |","|---|---:|---:|---:|---:|---:|---:|"]
    for region in ("all","zero","partial","high"):
        a=q if region=="all" else q[q.stratum==region]
        lines.append(f"| {region} | {len(a)} | "+" | ".join(f"{a[m].mean():.1%}" for m in MODELS)+f" | {estimate(a[kl]-a.SFT)} |")
    lines+=["","| Paired overall comparison | Difference in pp [95% CI] |","|---|---:|"]
    for i,m in enumerate(MODELS):
        for ref in MODELS[:i]:
            lines.append(f"| {m} − {ref} | {estimate(q[m]-q[ref])} |")
    lines+=["","## Observed rescue, regression and retention","",
            "| Arm | Historical zero → any | Historical partial/high → zero | Historical high → high | Historical high → any | Paired Initial any → zero |",
            "|---|---:|---:|---:|---:|---:|"]
    for m in MODELS:
        v=[zero[m]>0,q.loc[q.stratum!="zero",m]==0,high[m]>=.5,high[m]>0,q.loc[q.Initial>0,m]==0]
        lines.append(f"| {m} | "+" | ".join(map(fraction,v))+" |")
    shared=zero.loc[zero.SFT>0,kl]>0
    lines+=["",f"KL retained {fraction(shared)} of the specific historical-zero questions rescued by SFT, and rescued {int(((zero.SFT==0)&(zero[kl]>0)).sum())} others. Sampling at K32 provides finite evidence about recovery. Rescue rates with intervals overlapping zero difference cannot establish equal rescue capability.","",
            "## Response behavior","",
            "Lengths and truncation cover all 3,200 Validation draws per model. Extraction and parse rates use the 2,816 draws with known references. Conditional accuracy uses the parsed subset.","",
            "| Arm | Median tokens [P25, P75] | Mean | At 4,096 cap | Final span extracted | Parsed | Correct given parsed |","|---|---:|---:|---:|---:|---:|---:|"]
    for r in d.itertuples():
        lines.append(f"| {r.model} | {r.median:,.0f} [{r.p25:,.0f}, {r.p75:,.0f}] | {r.mean:,.0f} | {r.cap:.1%} | {r.span:.1%} | {r.parsed:.1%} | {r.conditional:.1%} |")
    lines+=["","## Objective and training dynamics","",
            "The arm starts at the pinned Qwen3-4B-Instruct-2507 Initial checkpoint. The original four-rank sampler ordering, frozen manifest (SHA-256 `401e52ccb32a250fe8f450505aa1cb8444fc99902cdfda9950ae642a0b802f4b`), global batch of 16, optimizer, LR schedule, teacher-forced prefixes, template and masks are shared with standard SFT. Both losses use the original per-example supervised next-token mean, averaged over microbatches and ranks. Forward KL computes Initial-to-student divergence over the entire vocabulary in FP32. Its coefficient is 0.1. The Initial model runs in evaluation mode with gradients disabled.",
            "", "The asymmetric distribution test checks direction, the gradient, target alignment, zero-weight CE equivalence and padding. The optimizer smoke compares CE with native CE on actual logits, checks initial KL, a nonzero post-update student KL gradient and absence of reference gradients. A separate process reloads step 1 to reproduce step 2, including optimizer, scheduler and data cursor. [Optimizer smoke evidence](sft_kl_0p1/smoke_validation.json) · [Resolved settings](sft_kl_0p1/formal/resolved.yaml)","",
            "| Updates | CE | Raw KL (nats/token) | Weighted KL | Total | Pre-clip grad norm |","|---|---:|---:|---:|---:|---:|"]
    metrics=pd.DataFrame(records(ARM/"formal/steps.jsonl")).drop_duplicates("step",keep="last").sort_values("step")
    assert list(metrics.step)==list(range(1,126))
    for label,a in [("1",metrics.iloc[:1]),("2–10",metrics.iloc[1:10]),("54–63",metrics.iloc[53:63]),("116–125",metrics.iloc[-10:])]:
        lines.append(f"| {label} | "+" | ".join(f"{a[c].mean():.6f}" for c in ["ce","kl","weighted_kl","total","gradient_norm"])+" |")
    costs=pd.DataFrame(records(ARM/"cost.jsonl"))
    costs["hours"]=[r.elapsed*(len(r.gpus.split(",")) if r.gpus else 0)/3600 for r in costs.itertuples()]
    formal=costs[costs.stage=="formal"]
    original=json.loads((EXP/"runs/sft_pilot/training_audit.json").read_text())
    lines+=["",f"Formal training consumed {formal.elapsed.sum()/60:.1f} wall minutes and {formal.hours.sum():.2f} allocated GPU-hours. Standard SFT consumed {original['actual_gpu_hours']:.2f} GPU-hours. Peak per-GPU allocation was {metrics.peak_allocated_bytes.max()/2**30:.2f} GiB, versus {original['peak_allocated_GiB']:.2f} GiB for standard SFT. Smoke and resume used {costs[costs.stage.isin(['smoke','resume'])].hours.sum():.2f} GPU-hours. Validation allocations totaled {costs[costs.stage.str.match('selection-|val32')].hours.sum():.2f} GPU-hours. The ledger includes process setup and checkpoint I/O.",
            "", "Raw KL measures drift on teacher-forced demonstration prefixes. The behavioral comparison measures free-running independent solutions. This single run constrains conclusions about other seeds, prompts and checkpoints.","",
            "[Per-update losses, gradients, LR, memory and time](sft_kl_0p1/formal/steps.jsonl) · [Cost ledger](sft_kl_0p1/cost.jsonl) · [Question-level results](sft_kl_0p1/validation_questions.csv) · [Response metrics](sft_kl_0p1/validation_behavior.csv)"]
    target=EXP/"SFT_KL_0P1_REPORT.md"
    tmp=target.with_suffix(".tmp");tmp.write_text("\n".join(lines)+"\n");tmp.replace(target)


if __name__=="__main__":
    main()
