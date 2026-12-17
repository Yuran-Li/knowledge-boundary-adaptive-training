from presentation import *
def fmt(x,n=3):
    return '—' if pd.isna(x) else f'{x:.{n}f}'
def pct(x):
    return '—' if pd.isna(x) else f'{100*x:.2f}%'
def ci(r,k='value'):
    return f'{fmt(r[k])} [{fmt(r.lower95)}, {fmt(r.upper95)}]'
def table(headers,items):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(map(str,r))+' |' for r in items])
def write_report():
    df,cols=get_frame(True);p=df[df.initial_count==0]
    aa=read('feature_associations');ss=read('feature_stratified_results');pred=read('predictive_analysis');sel=read('selective_supervision_analysis')
    extras(df,cols);make_figs(p,aa,ss,sel)
    delta=read('predictive_increments');dist=read('sft_only_vs_opsd_acquired')
    def assoc(feature,outcome='advantage',cohort='primary414'):
        return aa[(aa.cohort==cohort)&(aa.outcome==outcome)&(aa.feature==feature)].iloc[0]
    def estimate(model,cohort='primary414',outcome='advantage'):
        return pred[(pred.cohort==cohort)&(pred.outcome==outcome)&(pred.model==model)].iloc[0]
    def inc(other,cohort='primary414',outcome='advantage'):
        return delta[(delta.cohort==cohort)&(delta.outcome==outcome)&(delta.contrast=='D minus '+other)].iloc[0]
    doc=['# Phase 4A · 训练前行为能否预测哪道题更受益于 SFT？']
    def h(t):doc.append('## '+t)
    def add(t):doc.append(t)
    gain=estimate('D');ctrl=estimate('A');d_vs_a=inc('A')
    add(f'414 道 fresh Initial K16 未解题中，SFT 与 Full-solution OPSD 共新解出 131 道，交集仅 18 道。完整特征模型对逐题 SFT − OPSD 准确率差的折外 Spearman ρ 为 {fmt(gain.spearman)}，基础控制模型为 {fmt(ctrl.spearman)}，配对差为 {ci(d_vs_a,"estimate")}。单变量关联、折外预测与模拟预算收益分别报告。')
    h('队列与观察终点')
    add('所有 461 题都来自历史 Initial K8 全错区，且属于冻结的 Phase 2 共同训练清单。Phase 1C 的 A 表示新 C0 K8 至少一次成功，B1/B2 表示 C0 全错、Relation K8 分别有 1–7/8 次成功，C 表示两种条件均全错。Phase 2 fresh Initial K16 又独立采样了 16 次，其中 414 题全错，47 题至少一次正确。主分析使用这 414 题，次分析使用全部 461 题；另对两者各自剔除 B2。两种训练臂均使用全部 461 题。所有特征和终点都来自训练题，未读取确认集或测试集。')
    add('每题匹配 Initial、Full-solution OPSD 与 Full-solution LoRA-SFT 各 16 条独立回答。Y1、Y2 是两种训练臂相对 Initial 的准确率增量，Y3 是 SFT − OPSD。新获取要求 Initial 全错且训练后至少一次正确。新增混合奖励要求 Initial 全错且训练后固定的 0–7 或 8–15 组至少一组有 1–7 次成功。全队列的二元获取与新增混合奖励指标在最初已解题上取 0；这部分不能解释为获取失败。两项训练都看过这些题，折外预测检验的是问题间的可预测性。')
    add(f'在 414 道主分析题上，SFT 的准确率高于 OPSD 的有 {(p.advantage>0).sum()} 题，两者相等的有 {(p.advantage==0).sum()} 题，OPSD 更高的有 {(p.advantage<0).sum()} 题。大量并列限制了对单道题收益的区分度。')
    h('Q1 · 两种方法解出的题有多大交集？')
    for tag,title in [('acquisition','独立获取'),('mixed_reward','新增固定 G8 混合奖励')]:
        add('### '+title)
        z=read(tag+'_overlap')
        add(table(['组','N','Both','仅 SFT','仅 OPSD','均无','并集','Jaccard','P(SFT | OPSD)'.replace('|','∣'),'P(OPSD ∣ SFT)'],
            [[r['group'],r.n,*[f'{r[k]} ({pct(r[k+"_rate"])})' for k in LABELS],r.union,fmt(r.jaccard),pct(r.p_sft_given_opsd),pct(r.p_opsd_given_sft)] for _,r in z.iterrows()]))
    add('在新获得独立解答的 131 题中，113 题只有一种方法成功。C 组贡献了 75/90 道 SFT-only 题。固定 G8 的交集为 17 题。Pass@16 和 G8 混合是不同终点，例如全对的 G8 可以贡献一次解题成功却没有组内奖励差异。')
    reward=read('reward_availability')
    add(table(['队列','方法','Avg@16','Pass@16','固定 G8 混合率','无放回预期 G4','无放回预期 G8'],
        [[r.cohort,r.arm,pct(r.avg),pct(r['pass']),pct(r.fixed_mixed),pct(r.expected_g4),pct(r.expected_g8)] for _,r in reward[(reward.group=='overall')&reward.cohort.isin(['primary414','all461'])].iterrows()]))
    add('无放回概率按每题 K16 正确数 s 精确计算 1 − [C(s,G) + C(16−s,G)] / C(16,G)，再按题取均值。固定 G8 保留原始样本索引。两种口径的逐题结果均已保存。')
    h('特征定义、缺失和统计方法')
    add('答案一致性直接复用 Phase 2 缓存的抽取器输出，即固定 Numina Math-Verify 解析对象的字符串。众数比例以可解析回答为分母；不同答案数是观察到的唯一值数；成对一致率为同答案有序对数除以 n(n−1)。经验答案熵为 −Σ p log p（nats），一次可解析时为 0。没有可解析回答时不同答案数为 0，众数和熵缺失；成对一致率至少需要两次可解析。可解析率始终以全部 16 次为分母。等价类熵另用项目已有的闭合 boxed 提取和 Math-Verify 双向等价聚类，仅对可解析回答的闭合答案片段计算，至少需要两条成功聚类的回答。这个确定性数学等价实现与文本 NLI 的语义度量有不同含义。')
    add('冻结 Initial 使用原问题模板和原始生成 token ID 教师强制打分，包括原始保留的终止 token。每步用 BF16 模型的未变温全词表 logits，转 FP32 后计算 H = −Σ p log p。第一个响应 token 从最后一个提示 token 的位置预测；前段取 ceil(0.2T) 个 token，全段取 T 个。每题平均 16 次的前段熵、全段熵以及逐回答的前段/全段比。参考解答 NLL 是原问题条件下每个存储解答内容 token 的负对数概率均值；仅对原文本打分，排除训练序列额外附加的 EOS 和换行。所有序列逐条前向，不包含 padding，词表投影按 128 个位置分块。基础控制使用裸题 token 长度、原解答 token 长度、Initial 平均回答长度、实际 length 终止率和可解析率。')
    timeouts=sum(r.get('status')=='equivalence_timeout' for f in (OUT/'cache').glob('equivalence_*.json') for r in json.loads(f.read_text()))
    add(f'等价类熵逐题保留已聚类回答数与失败记录。整题聚类超时数为 {timeouts}，其他缺失源于少于两条可聚类答案。')
    add(table(['特征（有效数）','主队列 / 414','次队列 / 461','主队列缺失'],[[NAMES[c],int(p[c].notna().sum()),int(df[c].notna().sum()),int(p[c].isna().sum())] for c in cols]))
    add('连续终点报告 Spearman，二元终点报告以特征越大越阳性为方向的 AUROC。所有置信区间均为 10,000 次按题重采样的百分位数，保留同题各方法和所有回答。每次在重采样数据内重算平均秩。二元样本只出现一个类别时 AUROC 未定义。连续特征按最接近四分位数的累计频数分箱，合并重复边界，始终保留相同取值。各箱均值及配对收益区间见 [完整分箱表](feature_stratified_results.csv)。未进行多重检验校正。')
    h('Q2–Q4 · 哪些训练前行为与获取方式有关？')
    add('Q2 将 90 道 SFT-only 与 41 道 OPSD 能获取的题（包含 Both）直接比较。表中是去除各特征缺失后的均值和差值；区间在两个互斥组内分别按题重采样。完整四组的分位数和有效题数见 [组间分布](feature_distributions.csv)。')
    add(table(['特征','仅 SFT','OPSD 可获取','差 [95% CI]'],[[NAMES[r.feature],fmt(r.sft_mean),fmt(r.opsd_mean),ci(r,'difference')] for _,r in dist[(dist.cohort=='primary414')&dist.feature.isin(['relation_avg','pair_agreement','reference_nll','early_entropy','initial_length','parseable','group_C'])].iterrows()]))
    add('SFT-only 的 90 题中有 75 题（83%）属于 C 组，OPSD 能获取的 41 题中有 21 题（51%）属于 C 组。这个分布差异同时受到 C 组在原队列中占比很高的影响。')
    add(f'Q3：Relation Avg@8 与 OPSD gain 的 ρ 为 {ci(assoc("relation_avg","opsd_gain"))}，与 SFT gain 为 {ci(assoc("relation_avg","sft_gain"))}，与相对收益 Y3 为 {ci(assoc("relation_avg"))}。剔除 B2 后相应的相对收益 ρ 为 {ci(assoc("relation_avg",cohort="primary_no_B2"))}。Relation 辅助下的解题率可以关联某一方法的绝对获取，却未必能区分哪种监督更好。')
    add(f'Q4：在可计算成对一致率的 {assoc("pair_agreement").n} 题上，Initial 错误答案的一致率与 Y3 的 ρ 为 {ci(assoc("pair_agreement"))}，众数频率为 {ci(assoc("dominant"))}，答案熵为 {ci(assoc("answer_entropy"))}。剔除 B2 后成对一致率的 ρ 为 {ci(assoc("pair_agreement",cohort="primary_no_B2"))}。缺少可解析结尾的题对这些估计没有贡献。')
    h('Q5–Q7 · 前向特征和新增预测信息')
    add('按题重复 5 次五折交叉验证。所有特征组和目标共用同一队列内的划分（种子 42）。每折只在训练题上拟合中位数填补、缺失指示、标准化和模型；固定 Ridge α=10、逻辑回归 C=1。无调参。A 为五项基础控制；B 加答案一致性与熵；C 在 A 上加 Phase 1C 的连续指标和冻结分组指示；D 使用全部特征。每题五个折外预测取平均后再计算下表。常量基线使用每个训练折的均值/阳性率，拼接后各题的预测可能不同，会产生机械性的负秩相关；真正固定的同分排序 AUROC 为 0.5、平均精确率为阳性率、Spearman 无定义。')
    add(table(['模型','ρ(Y3)','MAE','R²','SFT AUROC / AP','OPSD AUROC / AP'],[[m,fmt(estimate(m).spearman),fmt(estimate(m).mae),fmt(estimate(m).r2),*[' / '.join(fmt(estimate(m,outcome=target)[v]) for v in ['auroc','auprc']) for target in ['sft_acquired','opsd_acquired']]] for m in ['Constant','A','B','C','D','D_without_NLL','D_without_token_entropy']]))
    add(f'主队列的阳性率分别为 SFT {pct(p.sft_acquired.mean())} 和 OPSD {pct(p.opsd_acquired.mean())}。AP 是 average precision。折外增量区间按匹配的折外预测对题重采样，没有重复拟合整个交叉验证流程。')
    add(f'Q5：参考解答 NLL 与 Y3 的单变量 ρ 为 {ci(assoc("reference_nll"))}。在完整模型中加入 NLL 对折外 ρ 的增量为 {ci(inc("D_without_NLL"),"estimate")}。')
    add(f'Q6：前 20% token 熵与 Y3 的 ρ 为 {ci(assoc("early_entropy"))}，前段/全段比为 {ci(assoc("entropy_ratio"))}。前段熵对 SFT 与 OPSD 获取的 AUROC 分别为 {ci(assoc("early_entropy","sft_acquired"))} 和 {ci(assoc("early_entropy","opsd_acquired"))}。加入三项 token 熵特征对折外 ρ 的增量为 {ci(inc("D_without_token_entropy"),"estimate")}。')
    add(table(['队列','题数','A 的 ρ','D 的 ρ','D−A 配对差 [95% CI]','D 的 R²'],[[k,int(estimate('D',k).n),fmt(estimate('A',k).spearman),fmt(estimate('D',k).spearman),ci(inc('A',k),'estimate'),fmt(estimate('D',k).r2)] for k in cohorts(df)]))
    add(f'Q7：对 Y3，完整模型与实际逐题差有一定排序关联；相对基础控制的增量为 {ci(d_vs_a,"estimate")}。SFT 获取及 OPSD 获取的折外 AUROC 增量分别为 {ci(inc("A",outcome="sft_acquired"),"estimate")} 与 {ci(inc("A",outcome="opsd_acquired"),"estimate")}。')
    add(f'完整模型的排序改进在剔除 B2 后仍存在。它解释的 Y3 方差有限（折外 R² = {fmt(gain.r2)}），平均绝对误差从 A 的 {fmt(ctrl.mae)} 变为 D 的 {fmt(gain.mae)}。这些结果支持尝试排序，对单题的数值收益预测仍需谨慎。逐组移除后，token 熵的排序增量区间高于零，参考 NLL 的区间跨零。')
    h('Q8 · 有限 SFT 预算的回顾性排序')
    add('按 Model D 的五次折外 Y3 平均预测排序。预算四舍五入到整数题数，平分时用固定、与结果无关的顺序。随机分配用同一预算下均匀随机选择的精确期望；Oracle 仅按观察到的 Y3 排序，优化目标为 Avg@16。每次 bootstrap 重新在抽中的题目上执行整数预算与排序，保留原有折外分数。下表的增量单位为百分点，完整数据含所有策略、三个核心终点及预期 G4/G8、各策略配对区间。')
    z=sel[(sel.cohort=='primary414')&(sel.metric=='avg')]
    def budgetrow(b):
        t=z[z.budget==b].set_index('policy');r=t.loc['Model D']
        return [pct(b),int(r.allocated_sft),*[pct(t.loc[k,'estimate']) for k in ['Model D','Random','All OPSD','All SFT','Oracle']],
                f'{100*r.vs_random:+.2f} [{100*r.vs_random_lo:+.2f}, {100*r.vs_random_hi:+.2f}]']
    add(table(['预算','SFT 题数','D Avg@16','随机','全 OPSD','全 SFT','Oracle','D−随机 (pp)'],[budgetrow(b) for b in sorted(z.budget.unique())]))
    add(table(['预算','D Pass@16','随机 Pass@16','D 固定 G8 混合率','随机固定 G8 混合率'],[[pct(b),*[pct(sel[(sel.cohort=='primary414')&(sel.budget==b)&(sel.policy==k)&(sel.metric==m)].estimate.iloc[0]) for m in ['pass','fixed_mixed'] for k in ['Model D','Random']]] for b in sorted(z.budget.unique())]))
    observed=z[(z.policy=='Model D')&(z.budget<1)&(z.vs_random_lo>0)]
    add('在 95% 配对区间的下界高于随机分配的部分预算中，Avg@16 对应的预算为 '+('、'.join(pct(b) for b in observed.budget) if len(observed) else '无')+'。该组合为两个各自用全队列训练的检查点拼接逐题观测。实际混合训练会改变梯度与跨题影响；该分析也无法从聚合的 held-out 准确率反推逐题遗忘。')
    half=z[(z.budget==.5)&(z.policy=='Model D')].iloc[0]
    add(f'与只按基础控制模型 A 排序相比，50% 预算下 Model D 的 Avg@16 高 {100*half.vs_controls:.2f} 个百分点，配对区间 [{100*half.vs_controls_lo:.2f}, {100*half.vs_controls_hi:.2f}]。全部四个部分预算下 D 相对 A 的此项区间均包含零。预算收益中有相当部分可用廉价控制特征获得。')
    h('Q9 · 对后续课程实验的含义')
    add('两种监督的获取集合重合较少，C 组尤其明显；仅依靠 Relation 辅助成功率会漏掉大量 SFT-only 题。可把基础长度/完成度与错误答案一致性作为低成本排序基线，预注册预算与主要终点，并将随机分配作为同预算对照。先用独立训练种子和未参与拟合的题验证增量，再决定是否承担全词表前向特征的计算成本。下一阶段需实际训练后测量独立获取、固定组奖励可用性及 held-out 保留。')
    h('局限、用量与复现')
    cost=read('compute_costs').iloc[-1]
    add(f'新增运算仅为冻结 Initial 的教师强制前向，覆盖 {int(cost.trajectories):,} 条历史轨迹、{int(cost.response_tokens):,} 个原始响应 token 和 {int(cost.reference_tokens):,} 个参考解答 token。逐题计时加每个工作进程的模型与分词器启动时间共 {cost.gpu_hours:.3f} GPU 小时；CPU 分析不占 GPU。所有特征均在训练前资源上定义，训练后回答仅用于构建终点。')
    add('K16 是有限次抽样，题目在只成功一次与完全未成功间会波动。类别、收益和 oracle 排序共享同组 K16 观测。题目困难程度、长度、答案格式与训练资源可能共同影响特征和结果。问题自助法与重复折外评估都无法量化换训练种子或换题库后的变化。只观察了两种完整训练方案，无法归因到单一损失项。')
    add('从本目录运行 `bash reproduce.sh`，默认复用已有逐题缓存。输入文件校验见 [输入指纹](input_hashes.json)，折外分数与每次折号见 [预测明细](out_of_fold_predictions.csv)，配对排序增量见 [增量表](predictive_increments.csv)，所有输出图见 [figures](figures/)。')
    (OUT/'PHASE4A_SUPERVISION_PREDICTABILITY_REPORT.md').write_text('\n\n'.join(doc)+'\n')
if __name__=='__main__':write_report()
