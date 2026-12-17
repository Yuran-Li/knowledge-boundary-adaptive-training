from itertools import combinations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import *

GUIDED = CONDITIONS[1:]
PAIRS = list(combinations(GUIDED, 2))


def interval(values):
    v = np.asarray(values.dropna(),dtype=float)
    if not len(v):
        return [np.nan]*3
    rng = np.random.default_rng(42)
    estimates = rng.choice(v, size=(10000,len(v)),replace=True).mean(axis=1)
    return [v.mean(), *np.quantile(estimates,[.025,.975])]


def table(data):
    header = list(data.columns)
    body = data.round(4).astype(object).where(data.notna(), "N/A")
    return "\n".join("| " + " | ".join(map(str, row)) + " |"
                     for row in [header, ["---"] * len(header), *body.itertuples(index=False, name=None)])


def analyze(out, rows, reliance, qs, guidance):
    df = pd.DataFrame(rows).sort_values(["id","condition","sample_index"])
    keys = ["id","condition","sample_index"]
    correct = df[(df.condition!="C0") & (df.reward==1)]
    merged = correct[keys+["output_tokens","finish_reason"]].merge(reliance,on=keys+["output_tokens","finish_reason"],
                                    how="outer",indicator=True,validate="one_to_one")
    assert merged._merge.eq("both").all() and np.isfinite(reliance.reliance.astype(float)).all()
    assert set(map(tuple,df[keys].values)) == {(q["id"],c,i) for q in qs for c in CONDITIONS if c=="C0" or (q["id"],c) in guidance for i in range(8)}
    assert not df.duplicated(keys).any() and df.grade.isin(["correct","incorrect","unparseable"]).all()
    df["stop"] = df.finish_reason.eq("stop")
    df["length_limit"] = df.finish_reason.eq("length")
    df["parseable"] = df.grade.ne("unparseable")
    g = df.groupby(["id","condition"])
    qm = g.agg(correct=("reward","sum"),accuracy=("reward","mean"),mean_length=("output_tokens","mean"),
               natural=("stop","mean"),length_limit=("length_limit","mean"),parseable=("parseable","mean"))
    qm["pass8"] = qm.correct.gt(0).astype(float)
    qm["mixed8"] = qm.correct.between(1,7).astype(float)
    groups = df.groupby(["id","condition",df.sample_index//4]).reward.sum()
    qm["mixed4"] = groups.between(1,3).groupby(level=[0,1]).mean()
    qm["all_zero4"] = groups.eq(0).groupby(level=[0,1]).mean()
    qm["reliance"] = reliance.groupby(["id","condition"]).reliance.mean()
    qm["successful_length"] = correct.groupby(["id","condition"]).output_tokens.mean()
    qm.to_csv(out/"question_metrics.csv")
    wide = {c:qm.reset_index().query("condition == @c").set_index("id") for c in CONDITIONS}
    base = wide["C0"]
    summary=[]; comparisons=[]; distributions=[]
    for c in CONDITIONS:
        m = wide[c]
        d = df[df.condition==c]
        t = reliance[reliance.condition==c]
        summary.append(dict(condition=c,questions=len(m),responses=len(d),missing_questions=len(qs)-len(m),all_zero4=m.all_zero4.mean(),conditional_accuracy=d.loc[d.parseable,"reward"].mean(),avg8=m.accuracy.mean(),pass8=m.pass8.mean(),
            accuracy_gain=(m.accuracy-base.accuracy).mean(),newly_recovered=int(((m.pass8==1)&(base.pass8==0)).sum()),
            mixed8=m.mixed8.mean(),mixed4=m.mixed4.mean(),all_zero=(m.correct==0).mean(),all_one=(m.correct==8).mean(),
            natural=m.natural.mean(),length_limit=m.length_limit.mean(),parseable=m.parseable.mean(),
            unparseable=1-m.parseable.mean(),mean_length=d.output_tokens.mean(),median_length=d.output_tokens.median(),
            **{f"length_p{p}":d.output_tokens.quantile(p/100) for p in [10,25,75,90]},
            mean_reliance=t.reliance.mean(),median_reliance=t.reliance.median(),
            **{f"correct_{i}":(m.correct==i).sum() for i in range(9)}))
        if c=="C0":
            continue
        for metric in ["accuracy","pass8","mixed8","mixed4","natural","parseable","mean_length"]:
            comparisons.append([c,"C0","all",metric,len(m),*interval(m[metric]-base[metric])])
        for label, subset in [("all",t),("natural",t[t.finish_reason=="stop"])]:
            for level, values in [("trajectory",subset.reliance),("question",subset.groupby("id").reliance.mean())]:
                distributions.append([c,label,level,len(values),values.mean(),*values.quantile([.1,.25,.5,.75,.9])])
    for a,b in PAIRS:
        mask = wide[a].pass8.eq(1)&wide[b].pass8.eq(1)
        for metric in ["reliance","accuracy","successful_length","mean_length"]:
            delta=(wide[a][metric]-wide[b][metric])[mask].dropna()
            comparisons.append([a,b,"both successful",metric,len(delta),*interval(delta)])
    summary=pd.DataFrame(summary)
    summary.to_csv(out/"condition_summary.csv",index=False)
    pairs=pd.DataFrame(comparisons,columns="first second subset metric questions difference lower95 upper95".split())
    pairs.to_csv(out/"paired_comparisons.csv",index=False)
    dist=pd.DataFrame(distributions,columns="condition termination level n mean p10 p25 median p75 p90".split())
    dist.to_csv(out/"reliance_distributions.csv",index=False)
    matched = []
    for group in PAIRS + [GUIDED]:
        ids = set.intersection(*(set(wide[c].index[wide[c].pass8.eq(1)]) for c in group))
        for c in group:
            subset = reliance[reliance.condition.eq(c) & reliance.id.isin(ids)]
            for label, trajectories in [("all", subset), ("natural", subset[subset.finish_reason.eq("stop")])]:
                for level, values in [("trajectory", trajectories.reliance),
                                      ("question", trajectories.groupby("id").reliance.mean())]:
                    matched.append(["+".join(group), c, label, level, len(values), values.mean(),
                                    *values.quantile([.1,.25,.5,.75,.9])])
    matched = pd.DataFrame(matched,columns=["matched_conditions",*dist.columns])
    matched.to_csv(out/"matched_reliance_distributions.csv",index=False)
    coverage=pd.DataFrame({c:wide[c].pass8.astype(bool) for c in CONDITIONS})
    coverage.to_csv(out/"recovery_by_condition.csv")
    coverage=coverage.dropna().astype(bool)
    pattern=coverage.apply(lambda row:"".join(c for c in GUIDED if row[c]) or "none",axis=1)
    pattern = pd.Series(pattern,index=coverage.index,dtype=str) if len(coverage) else pd.Series(index=coverage.index,dtype=str)
    coverage["pattern"]=pattern
    coverage.to_csv(out/"recovery_membership.csv")
    overlap=[]
    for label, subset in [("all",coverage),("fresh C0 unsolved",coverage[~coverage.C0])]:
        row=dict(subset=label,questions=len(subset),unrecovered_any=((~subset.C0)&(subset.pattern=="none")).sum())
        row.update({c:subset[c].sum() for c in GUIDED})
        row.update({c+"_only":(subset.pattern==c).sum() for c in GUIDED})
        for group in PAIRS+[GUIDED]:
            row["".join(group)]=subset[list(group)].all(axis=1).sum()
        overlap.append(row)
    overlap=pd.DataFrame(overlap)
    overlap.to_csv(out/"coverage.csv",index=False)
    directory=out/"figures"
    directory.mkdir(exist_ok=True)
    def save(fig,name):
        fig.tight_layout()
        for ext in ("pdf","png"):
            fig.savefig(directory/f"{name}.{ext}",dpi=300,bbox_inches="tight")
        plt.close(fig)
    ax=summary.set_index("condition")[["avg8","pass8","mixed8","mixed4"]].rename(columns={
       "avg8":"Avg@8","pass8":"Pass@8","mixed8":"K8 mixed","mixed4":"G4 mixed"}).plot.bar(rot=0)
    ax.set(ylabel="Fraction",ylim=(0,1),xlabel="Condition")
    save(ax.figure,"effectiveness")
    grades=pd.crosstab(df.condition,df.grade,normalize="index").reindex(index=CONDITIONS,
              columns=["correct","incorrect","unparseable"],fill_value=0)
    ax=grades.plot.bar(stacked=True,rot=0,color=["#228833","#4477aa","#cc6677"])
    ax.set(ylabel="Fraction of responses",xlabel="Condition")
    save(ax.figure,"response_outcomes")
    ax=pd.crosstab(pattern,coverage.C0).reindex(index=["none","S","P","R","SP","SR","PR","SPR"],
             columns=[False,True],fill_value=0).rename(columns={False:"C0 unsolved",True:"C0 solved"}).plot.bar(stacked=True,rot=0)
    ax.set(xlabel="Exact set of successful guidance conditions",ylabel="Questions")
    save(ax.figure,"recovery")
    fig,(ax,bx)=plt.subplots(1,2,figsize=(9,3.8))
    for c,marker in zip(GUIDED,["o","s","^"]):
        vals=np.sort(reliance[reliance.condition==c].reliance)
        if len(vals):
            ax.step(vals,np.arange(1,len(vals)+1)/len(vals),where="post",label=c)
        m=wide[c].dropna(subset=["reliance"])
        bx.scatter(m.accuracy,m.reliance,marker=marker,alpha=.6,label=c)
    ax.set(xlabel="Trajectory reliance (nats/token)",ylabel="Empirical cumulative fraction")
    bx.set(xlabel="Assisted accuracy",ylabel="Question mean reliance (nats/token)")
    bx.legend()
    if len(reliance): ax.legend()
    save(fig,"reliance")
    examples=[]
    by_id={q["id"]:q for q in qs}
    for c in GUIDED:
        t=reliance[reliance.condition==c].sort_values("reliance")
        if t.empty: continue
        for label,(_,r) in zip(["lowest","highest"],t.iloc[[0,-1]].iterrows()):
            examples.append(f"- {c}, {label}, {r.reliance:.5f} nats/token, sample {r.sample_index}, {r.id}. {by_id[r.id]['question']} Guidance: {guidance[r.id,c]}")
    unresolved=coverage.index[(coverage.pattern=="none")&~coverage.C0]
    candidates=qm[(qm.accuracy>=.5)&qm.reliance.notna()].nlargest(5,"reliance").reset_index()
    meta=pd.read_csv(D/"archived_failure_metadata.csv").set_index("id")
    detailed=qm.reset_index().join(meta.failure_pattern,on="id")
    if (D/"guidance_manifest.jsonl").exists() and out==D:
        manifest=read("guidance_manifest.jsonl")
        verdict={(r["id"],c):r["flags"][c]["verdict"] for r in manifest for c in GUIDED}
        detailed["quality"]=[verdict.get((r.id,r.condition),"baseline") for r in detailed.itertuples()]
    else:
        detailed["quality"]="fixture"
    detailed.to_csv(out/"question_metrics.csv",index=False)
    def aggregate(frame,by):
        stats=frame.groupby(by).agg(questions=("id","size"),avg8=("accuracy","mean"),pass8=("pass8","mean"),
              mixed4=("mixed4","mean"),length_limit=("length_limit","mean"),parseable=("parseable","mean"),
              mean_length=("mean_length","mean"),mean_question_reliance=("reliance","mean"),defined_reliance=("reliance","count"))
        stats["conditional_accuracy"]=stats.avg8/stats.parseable.where(stats.parseable>0)
        return stats.reset_index()
    subgroup=aggregate(detailed,["failure_pattern","condition"])
    subgroup.to_csv(out/"failure_pattern_comparison.csv",index=False)
    clean=detailed[~detailed.quality.isin(["uncertain","invalid","unavailable"])]
    aggregate(clean,["condition"]).to_csv(out/"quality_sensitivity.csv",index=False)
    available=[]
    pooled=pd.DataFrame({c:wide[c].pass8 for c in CONDITIONS})
    for cohort,frame in [("all",pooled),("fresh C0 unsolved",pooled[pooled.C0.eq(0)])]:
        for names in [(c,) for c in GUIDED]+PAIRS+[GUIDED]:
            common=frame[list(names)].dropna()
            available.append(dict(cohort=cohort,conditions="+".join(names),questions=len(common),
                                  recovered_all=int(common.eq(1).all(axis=1).sum())))
    available=pd.DataFrame(available)
    available.to_csv(out/"available_coverage.csv",index=False)
    text=["# Guidance-dependent learning pilot","## Configuration",
          "Seed 42, 100 historical 0/8 training questions. Fresh matched seeds 2042–2049, independent decoding with the frozen Initial checkpoint, temperature 0.7, top-p 0.8, top-k 20, 4096 generated tokens. Consecutive sample indices 0–3 and 4–7 form the G4 groups. Rates are fractions. Each paired percentile interval uses 10,000 resamples of whole questions. See the frozen guidance manifest for teacher prompts and settings.",
          "## Table 1. Effectiveness",table(summary),"## Table 2. Recovery coverage",table(overlap), "Exclusive and unresolved counts use the complete four-condition cohort. Available-condition overlaps follow.", table(available),
          "## Table 3. Paired differences (first minus second)",table(pairs),"## Reliance and termination sensitivity",table(dist),
          "## Table 4. Exploratory failure-pattern analysis",table(subgroup),"## Successful guidance examples","\n".join(examples) or "No correct guided responses.",
          "## Representative unresolved questions","\n".join("- "+by_id[i]["question"]+" ("+i+")" for i in unresolved[:3]) or "None.",
          "## Candidates for a controlled learning experiment",
          "Among questions with at least four correct draws, the following have the largest question-level mean reliance.",table(candidates),
          "## Limitations","The historical 0/8 screen limits population inference. Reliance is conditional on success. Question matching addresses composition only on the shared recovered subset. This experiment measures neither parameter learning nor generalization."]
    (out/"GUIDANCE_LEARNING_PILOT_REPORT.md").write_text("\n\n".join(text)+"\n")


if __name__=="__main__":
    analyze(D,read("rollouts.jsonl"),pd.read_csv(D/"trajectory_reliance.csv"),questions(),hints())
    from audit_missing import main as append_missing_audit
    append_missing_audit()
