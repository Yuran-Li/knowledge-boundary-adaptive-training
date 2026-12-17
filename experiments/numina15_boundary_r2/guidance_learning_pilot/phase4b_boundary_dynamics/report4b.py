from figures4b import *
def tab(h,rs):return '\n'.join(['| '+' | '.join(h)+' |','|'+'|'.join(['---']*len(h))+'|']+['| '+' | '.join(map(str,r))+' |' for r in rs])
def pct(v):return '—' if pd.isna(v) else f'{100*v:.2f}%'
def pp(v,l,h):return f'{100*v:+.2f} [{100*l:+.2f}, {100*h:+.2f}]'
def cnt(a,n):return f'{int(a)}/{int(n)} ({pct(a/n) if n else "—"})'
def interval(row,field):return pp(row[field],row[field+'_lo'],row[field+'_hi'])
def report():
    dy=read('zero_region_dynamics').set_index('step');final=dy.loc[63];initial=dy.loc[0]
    tr=read('transfer_vs_resampling');rs=read('initial_resampling_baseline');q=read('question_level_trajectories')
    ac=read('acquisition_overlap_methods');ft=read('natural_recovery_features');cost=read('compute_costs')
    c=tr[(tr.cohort=='all500')&(tr.repeat=='InitialA')&(tr.checkpoint=='step63')].set_index('outcome')
    inc=c.loc['acquisition'];rep=rs[(rs.cohort=='all500')&(rs.baseline=='Initial')].iloc[0]
    omni=read('omni_validation_results');high=read('all_correct_retention');mx=read('mixed_region_performance')
    stats=read('checkpoint_summary');cp=stats.iloc[-1]
    doc=['# Phase 4B · Mixed-only RLVR 下的经验知识边界']
    def add(s):doc.append(s)
    def h(s):doc.append('## '+s)
    add(f'只训练 1,000 道历史 Mixed 题后，500 道未参与优化的历史 Zero 题上，最终 Avg@8 变化 {interval(final,"delta_avg")} 个百分点，Pass@8 变化 {interval(final,"delta_pass")} 个百分点。fresh Initial 0/8 的 {int(final.baseline_zero)} 题中，最终模型解出 {int(final.acquired)} 题；冻结 Initial 换种子解出 {int(rep.acquired)} 题。两者获取率差 {pp(inc.increment,inc.lower95,inc.upper95)} 个百分点。方括号为按题配对的 95% bootstrap 区间。')
    h('设计、输入隔离与预检')
    add(tab(['更新','累计 Mixed 题','累计生成 token','累计训练 GPU 小时'],[[int(r.step),int(r.exposure),f'{int(r.tokens):,}',f'{r.gpu_hours:.2f}'] for r in stats.itertuples()]))
    add('Zero 主评估在每个检查点使用相同问题、相同种子 2042–2049 和独立无提示生成。复用 Phase 1C 的全部 4,000 条 fresh C0。Phase 2 共有的 461 题另有种子 30000–30015 的 Initial K16。主重采样对照固定使用前八条，对另外 39 题补齐同一组种子的 K8。后八条只用于共同 461 题的敏感性分析。Mixed 与 All-correct 各自用 32000–32003 做新独立 K4。Omni 只评估历史 Validation 的 100 题，沿用 Phase 2 的 Initial K8、模板、种子、评分器及参考修正。')
    lost=cost[cost.stage=='training'].iloc[0]
    if lost.get('discarded_updates',0)>0:
        add(f"首次运行记录到第 54 步，最后完整断点在第 48 步。恢复了其模型、优化器和数据加载器，并从第 49 步继续。丢弃分支的 6 次更新、{int(lost.discarded_responses)} 条完整回答、{int(lost.discarded_tokens):,} 个生成 token 单列于 compute_costs.csv，未进入最终模型。原运行缺少退出回执，其 GPU 时间按启动至最后一条日志计算，因此总训练 GPU 小时是下界；设备显存采样峰值仅覆盖恢复后的窗口。")
    h('Q1–Q4 · 观察到的恢复、重复采样和新增奖励')
    add(tab(['更新','有效题数','Avg@8','Pass@8','Z / M / H','固定 G4 混合率','预期 G4 混合率','平均长度','截断','可解析','可解析中正确'],
        [[s,int(r.n),pct(r.avg),pct(r.passed),' / '.join(str(round(r.n*r[k])) for k in ['all_zero','mixed','all_correct']),pct(r.fixed_g4_mixed),pct(r.expected_g4_mixed) if 'expected_g4_mixed' in r else pct(r.expected_g4),f'{r.length:.0f}',pct(r.truncation),pct(r.parseable),pct(r.conditional_accuracy)] for s,r in dy.iterrows()]))
    add(f'Q1：最终相对 fresh Initial 的准确率差为 {interval(final,"delta_avg")} pp，解题率差为 {interval(final,"delta_pass")} pp。Q2：观察到 {cnt(final.acquired,final.baseline_zero)} 新解出；原本已解题中有 {cnt(final.regressed,final.baseline_positive)} 回退。净变化 {int(final.net):+d} 题（按题净变化区间 [{final.net_rate_lo*final.n:.0f}, {final.net_rate_hi*final.n:.0f}] 题）。')
    add('### Initial 重采样的参照范围')
    add(tab(['队列','基线 → 对照','新解出 / 基线全错','回退 / 基线已解','新增混合','净题数','Avg@8 变化 [CI] pp','Pass@8 变化 [CI] pp'],
        [[r.cohort,f'{r.baseline} → {r.repeat}',cnt(r.acquired,r.baseline_zero),cnt(r.regressed,r.baseline_positive),cnt(r.new_mixed,r.baseline_zero),int(r.net),interval(r,'delta_avg'),interval(r,'delta_pass')] for _,r in rs.iterrows()]))
    add(f'历史筛选的 500 道 0/8 在 fresh Initial 下有 {round(initial.n*initial.mixed)} 道变为 M，{round(initial.n*initial.all_correct)} 道变为 H，Pass@8 为 {pct(initial.passed)}。它们仍保留历史 Zero 标签。')
    add(tab(['最终终点','题数','训练后变化 (pp)','Initial 重采样变化 (pp)','两种变化之差 [CI] pp'],
        [[k,int(v.n),f'{100*v.post_change:+.2f}',f'{100*v.resampling_change:+.2f}',pp(v.increment,v.lower95,v.upper95)] for k,v in c.iterrows()]))
    verdict='区间完全高于零，支持本次运行的增量恢复。' if inc.lower95>0 else '区间完全低于零，本次运行的获取低于独立重采样。' if inc.upper95<0 else '区间包含零，无法区分增量获取与采样波动。'
    add('Q3：在相同 fresh Initial 失败题上比较最终模型与换种子的 Initial。'+verdict+' 区间以题为单位配对；主曲线跨检查点使用匹配种子，而 Initial 重采样使用不同种子。这一差别以及单次训练种子限制了因果解释。')
    add(f'Q4：基线全错题中有 {cnt(final.new_mixed,final.baseline_zero)} 在最终产生独立 G8 混合奖励，产生 {int(final.new_g4_from_zero_q)} 个固定 G4 混合组（总计 {2*int(final.baseline_zero)} 个）。全部 500 题中，固定 G4 从无混合到混合为 {int(final.new_g4_any)} 组，反向为 {int(final.lost_g4)} 组。全队列 G8 混合率变化 {interval(final,"delta_mixed")} pp。经验无放回 G4 混合概率为 1−[C(s,4)+C(8−s,4)]/C(8,4)，s 是同题 K8 正确数。新增混合组能提供组内奖励差异，能否改善后续 RLVR 仍需训练检验。')
    h('Q5–Q6 · 恢复发生的阶段与稳定性')
    add(tab(['更新','当前可解','累计观察可解','相对 fresh Initial 新取得','其中为混合','回退','净变化'],
        [[s,int(r.solvable),int(r.cumulative),cnt(r.acquired,r.baseline_zero),int(r.new_mixed),int(r.regressed),int(r.net)] for s,r in dy.iterrows()]))
    pers=read('recovery_persistence')
    add(tab(['首次新成功的更新','首次成功题数','下一检查点仍成功','最终仍成功'],
        [[s,int(g.first_positive_n.iloc[0]),cnt(g.iloc[1].solvable,g.iloc[1].first_positive_n) if len(g)>1 else '无下一检查点',cnt(g.iloc[-1].solvable,g.iloc[-1].first_positive_n)] for s,g in pers.groupby('first_step')]))
    add('类别互斥。Initial 已可解归 initially_solvable；全程全错归 persistently_unsolved；只在 Final 首次成功归 late_emerging；其他训练中首次成功者按 Final 是否成功，归 newly_solvable_and_retained 或 temporarily_solvable。更严格的 persistent 要求在 Final 前首次成功，且此后每个检查点均成功。AUC 用真实暴露比例做梯形积分。')
    add(tab(['轨迹类别','题数'],q.category.value_counts().items()))
    add(f'Q5：在首次出现独立成功的题目中，各阶段计数见上表；累计可解数从 {int(initial.cumulative)} 升至 {int(final.cumulative)}，最终当前可解为 {int(final.solvable)}。累计量随多次尝试自然增加。Q6：严格持续恢复共有 {int(q.persistent.sum())} 题。最后才首次成功者没有下一次观测，其后稳定性未知。九格的初始对比和相邻检查点矩阵见 [转移表](knowledge_boundary_transitions.csv)，K4 分半结果见 [敏感性表](zero_k4_sensitivity.csv)。')
    h('Q7 · 哪些训练前特征与自然恢复相关？')
    sub=ft[(ft.cohort=='fresh_zero')&(ft.outcome=='final_solvable')].set_index('feature')
    add(tab(['训练前特征','有效 / 缺失','阳性','最终恢复 AUROC [95% CI]'],
        [[k,f'{r.n:.0f} / {r.missing:.0f}',int(r.positives),f'{r.estimate:.3f} [{r.lower95:.3f}, {r.upper95:.3f}]'] for k,r in sub.iterrows()]))
    usable=sub.dropna(subset=['estimate']);strong=(usable.estimate-.5).abs().idxmax();r=usable.loc[strong]
    add(f'距 0.5 最远的单变量是 {strong}（AUROC {r.estimate:.3f}，区间 [{r.lower95:.3f}, {r.upper95:.3f}]）。这是探索性排序；多项特征共用有限的成功样本，未作多重检验校正。完整表包含成功率增益的 Spearman、混合奖励及持续恢复的 AUROC、有效样本数和剔除 B2 的敏感性。')
    add('特征仅来自 Phase 4A 冻结的 461 题。K16 答案和熵特征与主基线 Phase 1C 的 K8 种子完全分离，但 K16 同时用于 Initial 重采样对照；C0 Avg@8、Relation 增量和历史恢复组涉及主基线的 C0 样本。主特征队列进一步要求 fresh C0 0/8，部分特征因此为常量。报告单变量描述，未做独立验证，也未拟合路由器。')
    h('Q8 · 与直接监督的获取集合有多少重合？')
    for half in 'AB':
        g=ac[(ac.half==half)&(ac.comparison=='shared_phase1c')&(ac.kind=='method')]
        add('### '+('预先指定 K16 前八条' if half=='A' else 'K16 后八条敏感性'))
        add(tab(['方法','N','Avg@8','Pass@8','G8 混合','新解出','保留','回退'],[[r.method,int(r.n),pct(r.avg),pct(r.passed),pct(r.mixed),int(r.acquired),int(r.retained),int(r.regressed)] for r in g.itertuples()]))
    native=ac[ac.kind=='conditional_overlap']
    add(tab(['K16 半组','直接获取方法','直接新解出','其中 Mixed-only 最终可解','其中 Mixed-only 自身新解出'],
        [[r.half,r.method,int(r.denominator),int(r.also_final_solvable),cnt(r['count'],r.denominator)] for _,r in native.iterrows()]))
    add('方法表共享 Phase 1C fresh Initial 基线。上面的条件重叠表另以 Phase 2 相同种子的 Initial 半组认定直接监督获取，以 Phase 1C 相同种子认定 Mixed-only 获取。RLVR 与 OPSD/SFT 的评测种子不同。各方法训练集、直接暴露、目标和计算量均不同；重合回答的是观察到哪些相同题可以被解出。')
    h('Q9 · 直接训练题、历史已掌握题与 Omni Validation')
    for title,tabdata in [('1,000 道直接训练 Mixed 题 · K4',mx),('500 道观察 All-correct 题 · K4',high),('Omni 历史 Validation · K8',omni)]:
        add('### '+title)
        add(tab(['分组','检查点','配对 N','Avg','Pass','全错 / 混合 / 全对','新解出 / 保留 / 回退','均长','截断','可解析'],
            [[r.group,r.checkpoint,int(r.n),pct(r.avg),pct(r.passed),' / '.join(pct(r[k]) for k in ['all_zero','mixed','all_correct']),
              f'{r.acquired:.0f} / {r.retained:.0f} / {r.regressed:.0f}',f'{r.length:.0f}',pct(r.truncation),pct(r.parseable)] for _,r in tabdata.iterrows()]))
    m=mx.iloc[-1];v=high.iloc[-1];o=omni[(omni.group=='overall')&(omni.checkpoint=='step63')].iloc[0]
    add(f'Mixed 题最终 {round(m.all_correct*m.n)}/{int(m.n)} 为 K4 全对，{round(m.all_zero*m.n)}/{int(m.n)} 为 K4 全错。其 Avg@4 配对变化 {interval(m,"delta_avg")} pp。历史 All-correct 中，fresh Initial K4 全对的 {int(v.H_n)} 题有 {int(v.HtoM)} 道转为 Mixed，{int(v.HtoZ)} 道转为全错；全体 Avg@4 变化 {interval(v,"delta_avg")} pp。Omni 100 题中 {int(o.n)} 道在两个检查点均完全可判，Avg@8 变化 {interval(o,"delta_avg")} pp；保留 {cnt(o.retained,o.baseline_positive)}。未知参考分数保留为空值。')
    h('Q10 · 对延迟监督的含义')
    add('这项实验能检验训练其他题后，暂缓监督的题是否出现自主奖励，以及信号能否保持。'+verdict+' 后续决策应同时比较重复 Initial 采样、固定延迟后直接监督和实际延迟策略，并以独立种子复核持续恢复与 held-out 保留。个别题在某次检查点成功，不足以据此永久跳过直接监督。')
    h('统计、资源与复现')
    add('各区间均使用 10,000 次按题配对重采样，seed 42；条件率只在相应基线状态的题目内重采样。缺失评级保留，配对统计仅使用该比较完整可判的题。单训练种子的题目区间不涵盖训练种子不确定性。历史 K8、fresh K8、分半 K4 和 Omni K8 分别报告。')
    add(tab(['阶段','新回答数','新生成 token','GPU 小时'],[[s,f'{int(g.responses.sum()):,}',f'{int(g.tokens.sum()):,}',f'{g.gpu_hours.sum():.3f}'] for s,g in cost.groupby('stage')]))
    train=cost[cost.stage=='training'].iloc[0];evaluation=cost[cost.stage!='training']
    add(f'训练峰值为框架分配 {train.peak_allocator_gib:.2f} GiB，设备采样峰值 {int(train.peak_device_mib):,} MiB；评估 chunk 的设备占用采样最高 {int(evaluation.peak_device_mib.max()):,} MiB。训练按四卡启动至退出墙钟计时，评估按单卡工作块计时（包含首次模型装载）；数据准备、CPU 合并/判分和复用的历史推理不计新增 GPU 小时。')
    add('原始生成及逐条评分索引见 [raw_response_index.jsonl](raw_response_index.jsonl)，包括复用数据源。训练原生 FSDP 状态、优化器、dataloader 状态和四次可推理权重均已保留。默认运行 [reproduce.sh](reproduce.sh) 从现有缓存重算结果和八组图。')
    (OUT/'PHASE4B_BOUNDARY_DYNAMICS_REPORT.md').write_text('\n\n'.join(doc)+'\n')
if __name__=='__main__':figures();report()
