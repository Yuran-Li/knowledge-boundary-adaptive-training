from data5 import *
import ast
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def readcsv(n):return pd.read_csv(OUT/(n+'.csv'))
def tab(h,rr):return '\n'.join(['| '+' | '.join(h)+' |','|'+'|'.join(['---']*len(h))+'|']+['| '+' | '.join(map(str,r))+' |' for r in rr])
def pct(v):return '—' if pd.isna(v) else f'{v*100:.2f}%'
def pp(r):return f'{r.difference*100:+.2f} [{r.lower95*100:+.2f}, {r.upper95*100:+.2f}]'
def figsave(f,n):
    for t in ['pdf','png']:f.savefig(OUT/'figures'/f'{n}.{t}',dpi=240,bbox_inches='tight')
    plt.close(f)
def timeline(g,metric):
    z=g.set_index('checkpoint')
    return [[z.loc[t,metric] for t in ['Initial','R1',a+'2',a+'3']] for a in 'AB']
def figures(v,perf,ab,trans,loss,grad):
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    act=['RLVR','OPSD','SFT','SKIP'];colors=['#26658a','#218376','#c26831','#999999'];keys=[('shared',1),('A',2),('B',2),('A',3),('B',3)]
    labels=['Shared 1','A2','B2','A3','B3']
    f,ax=plt.subplots(figsize=(7,4),layout='constrained');bottom=np.zeros(5)
    for a,c in zip(act,colors):
        y=[((v.arm==arm)&(v['round']==r)&(v.action==a)).sum() for arm,r in keys]
        ax.bar(labels,y,bottom=bottom,color=c,label=a);bottom+=y
    ax.set_ylabel('Question visits');ax.legend(ncol=4,frameon=False);figsave(f,'01_objective_composition')
    f,axes=plt.subplots(1,3,figsize=(11,3.2),sharey=True,layout='constrained')
    for ax,d in zip(axes,['Zero','Mixed','All-correct']):
        g=v[v.historical_region==d];bottom=np.zeros(5)
        for a,c in zip(act,colors):
            y=[100*(z.action==a).mean() for arm,r in keys for z in [g[(g.arm==arm)&(g['round']==r)]]];ax.bar(labels,y,bottom=bottom,color=c,label=a);bottom+=y
        ax.set_title('Historical '+d);ax.tick_params(axis='x',rotation=30)
    axes[0].set_ylabel('Actions (%)');figsave(f,'02_routing_by_region')
    regions=['Zero','Mixed','All-correct','Omni','Omni high']
    f,axes=plt.subplots(1,5,figsize=(15,3.1),layout='constrained')
    for ax,d in zip(axes,regions):
        for arm,y,c in zip('AB',timeline(perf[perf.domain==d],'avg'),['#26658a','#c26831']):ax.plot(range(4),np.array(y)*100,'o-',label=arm,color=c)
        ax.set_xticks(range(4));ax.set_title(d);ax.set_xlabel('Round')
    axes[0].set_ylabel('Independent accuracy (%)');axes[0].legend();figsave(f,'03_region_accuracy')
    f,axes=plt.subplots(1,2,figsize=(9,4),layout='constrained')
    for ax,arm in zip(axes,'AB'):
        m=trans[trans.arm==arm].pivot(index=['from_round','action'],columns='next_state',values='rate').reindex(columns=['ZERO','MIXED','MASTERED'])
        im=ax.imshow(m,vmin=0,vmax=1,cmap='Blues',aspect='auto');ax.set_xticks(range(3),m.columns,fontsize=8);ax.set_yticks(range(len(m)),[f'R{r} {a}' for r,a in m.index],fontsize=8);ax.set_title('Arm '+arm)
    f.colorbar(im,ax=axes,label='Next-visit state fraction');figsave(f,'04_routing_transitions')
    f,ax=plt.subplots(figsize=(6,4),layout='constrained')
    for arm,c in zip('AB',['#26658a','#c26831']):
        x=timeline(perf[perf.domain=='Zero'],'avg')['AB'.index(arm)];y=timeline(perf[perf.domain=='All-correct'],'avg')['AB'.index(arm)]
        ax.plot(100*np.array(x),100*np.array(y),'o-',label='Arm '+arm,color=c)
        for j in [2,3]:ax.annotate(arm+str(j),(100*x[j],100*y[j]),xytext=(3,4),textcoords='offset points',fontsize=8)
    ax.set_xlabel('Historical Zero Avg@8 (%)');ax.set_ylabel('Historical All-correct Avg@4 (%)');ax.legend();figsave(f,'05_acquisition_retention')
    f,ax=plt.subplots(figsize=(7,4),layout='constrained');g=ab[(ab['first']=='B3')&(ab.second=='A3')&(ab.metric=='avg')].set_index('domain').loc[regions]
    ax.axvline(0,color='gray',ls=':');ax.hlines(range(len(g)),100*g.lower95,100*g.upper95,color='#26658a');ax.scatter(g.difference*100,range(len(g)));ax.set_yticks(range(len(g)),regions);ax.set_xlabel('B − A final accuracy (pp), 95% paired interval');figsave(f,'06_retention_ablation')
    f,axes=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
    for k,c in zip(['RLVR','OPSD','SFT','RET'],colors):
        l=loss[(loss.objective==k)&loss.examples.gt(0)];gr=grad[grad.objective==k]
        for ax,z,y in [(axes[0],l,'mean_unweighted'),(axes[1],gr,'weighted_gradient_l2')]:
            vals=[z.loc[(z.arm==a)&(z['round']==r),y].median() for a,r in keys]
            ax.plot(range(5),vals,'o-',label=k,color=c);ax.set_xticks(range(5),labels,rotation=30)
    axes[0].set_ylabel('Median unweighted loss');axes[0].set_yscale('symlog',linthresh=.001);axes[1].set_ylabel('Median pre-clip gradient norm');axes[1].set_yscale('log');axes[1].legend(fontsize=8);figsave(f,'07_objective_scale')
    f,axes=plt.subplots(1,2,figsize=(8,5),layout='constrained')
    from matplotlib.colors import ListedColormap
    for ax,arm in zip(axes,'AB'):
        z=v[v.arm.isin(['shared',arm])].pivot(index='id',columns='round',values='action');z=z.sort_values([1,2,3]);arr=z.apply(lambda c:c.map(dict(zip(act,range(4))))).to_numpy()
        im=ax.imshow(arr,aspect='auto',interpolation='nearest',cmap=ListedColormap(colors),vmin=-.5,vmax=3.5);ax.set_xticks(range(3),['R1','R2','R3']);ax.set_title('Arm '+arm)
    axes[0].set_ylabel('Questions sorted within arm by actions');cb=f.colorbar(im,ax=axes,ticks=range(4));cb.ax.set_yticklabels(act);figsave(f,'08_supervision_trajectories')
def main():
    v=pd.DataFrame(read(OUT/'routing_history.jsonl'));p=readcsv('checkpoint_performance');ab=readcsv('retention_ablation')
    tr=readcsv('knowledge_state_transitions');loss=readcsv('loss_components');grad=readcsv('gradient_diagnostics');c=readcsv('compute_costs')
    steps=readcsv('training_step_metrics');pool=readcsv('retention_pool_history');dr=readcsv('parameter_drift')
    draws=readcsv('retention_draws')
    def cp(dom,t):return p[(p.domain==dom)&(p.checkpoint==t)].iloc[0]
    def contrast(dom,a,b):
        return ab[(ab.domain==dom)&(ab['first']==a)&(ab.second==b)&(ab.metric=='avg')].iloc[0]
    doc=['# Phase 5A · KBAT 完整 2,000 题实验'];add=doc.append
    add(f'最终 B−A 的历史 Zero Avg@8 差为 {pp(contrast("Zero","B3","A3"))} 个百分点，历史 All-correct Avg@4 差为 {pp(contrast("All-correct","B3","A3"))} 个百分点。后者衡量训练集内保留。Omni Validation 的独立留出差为 {pp(contrast("Omni","B3","A3"))} 个百分点。方括号为按题配对的 95% bootstrap 区间。')
    add('## 设计与工程验证')
    add('完整冻结清单由 500 Zero、1,000 Mixed、500 All-correct 组成。所有 2,000 题每轮各访问一次，按当前学生的八次独立回答决定动作。历史标签仅用于初始保留池和分层报告。没有独立的 128 题训练阶段，也没有从训练池留出监测题。训练前的工程检查使用临时适配器；正式模型从原始 Initial 和 Phase 2 同一初始 LoRA 张量开始。')
    add('训练使用一个 rank-64、alpha-128、dropout-0 的共享 LoRA 和一个持久 AdamW，LR 1e−5，梯度裁剪 1。温度 0.7、top-p 0.8、top-k 20、4,096-token 上限。每次活跃批只更新一次。GRPO 用题内样本标准差、原 on-policy 单 minibatch 策略比与截断、0.001 的 low_var_kl 参考正则；每个 unpadded response 的 token-mean 再按题平均。零成功且无 OPSD 历史用冻结的特权教师对同一前缀做全词表反向 KL，重复失败用真实参考解答的响应 token 交叉熵。8/8 跳过直接优化。')
    add('B 仅在有 SFT 的批另按 ceil(SFT题数/2) 抽取活跃保留题的正确 Initial 轨迹。在相同无提示前缀上计算全词表 forward KL，系数为 SFT 题占活跃题的比例。A 不加此项。训练奖励与错误处理复用冻结 Numina 评分器，生成前同步并验证具体适配器。分叉包含 RNG、优化器、历史、保留池及轨迹游标；两臂使用相同顺序和种子，各自产生后续轨迹。工程证据与资源预估见 [CPU 测试](unit_test_report.md) 和 [GPU 测试](gpu_smoke_test_report.md)。')
    add('## Q1–Q4 · 共享参数与状态路由')
    eng=json.loads((OUT/'engineering/estimate.json').read_text())
    add(f'训练前工程实测稳态批耗时 {eng["seconds_per_batch_warm_estimate"]:.1f} 秒（仅一个不含冷启动的批）。当时预计训练 {eng["training_wall_hours"]:.1f} 小时、{eng["training_gpu_hours"]:.1f} GPU 小时，独立评估另需 {eng["estimated_evaluation_gpu_hours"]:.1f} GPU 小时，预计存储 {eng["estimated_storage_gib"]:.1f} GiB。')
    agg=steps.groupby(['arm','round'],sort=False)[['active','RLVR','OPSD','SFT','SKIP','tokens']].sum()
    add(tab(['阶段','轮','RLVR / MIXED','OPSD / ZERO','SFT / ZERO','SKIP / MASTERED','更新','保留抽取','唯一保留题','生成 token'],[
       [a,r,int(s.RLVR),int(s.OPSD),int(s.SFT),int(s.SKIP),int(steps[(steps.arm==a)&(steps['round']==r)].active.gt(0).sum()),int(pool[(pool.arm==a)&(pool['round']==r)].sampled.sum()),
        draws[(draws.arm==a)&(draws['round']==r)].id.nunique(),f'{int(s.tokens):,}'] for (a,r),s in agg.iterrows()]))
    add('Q1/Q2：所有实际动作均以当次 G8 和已提交历史逐题重算核验。共享第一轮只执行一次，SFT 次数为零。独立评估使用另存的匹配种子，与训练采样分离。')
    sup=readcsv('supervision_transition_analysis')
    add(tab(['臂','首访 ZERO','其中后来 SFT','先 MIXED 后才可能 SFT','OPSD 后下次 RLVR','SFT 后下次 RLVR','重复 SFT','曾 MASTERED 后回退'],[
       [r.arm,r.first_zero,r.first_zero_eventually_sft,r.mixed_before_sft,r.opsd_to_rlvr,r.sft_to_rlvr,r.repeated_sft,r.mastered_regression] for r in sup.itertuples()]))
    add(tab(['臂','轮次','前一动作','分母','下次 ZERO','下次 MIXED → RLVR','下次 MASTERED'],[
        [a,f'{r}→{r+1}',k,int(z.denominator.iloc[0]),*[int(z.set_index('next_state').loc[s,'count']) for s in ['ZERO','MIXED','MASTERED']]] for (a,r,k),z in tr.groupby(['arm','from_round','action']) if z.denominator.iloc[0]>0]))
    add('Q3：表中的 OPSD→MIXED/MASTERED 计数是观察到暂时无需 SFT 的题。没有同策略下去除 OPSD 的反事实对照，不能把这些转移都归因为 OPSD。Q4：SFT 后下次 MIXED 的题均实际进入 RLVR，末轮接受 SFT 的题无后续训练访次。独立检查点评估可以观测其末轮能力，但没有对它们再实施更新。')
    add(tab(['阶段','起始活跃保留池','轮末保留池','轮内最小','轮内最大','抽取次数','重复抽取'],[
        [f'{a}{r}',500 if r==1 else int(pool.loc[(pool.arm==('shared' if r==2 else a))&(pool['round']==r-1)].sort_values('batch').iloc[-1].active_pool),
        int(g.sort_values('batch').iloc[-1].active_pool),int(g.active_pool.min()),int(g.active_pool.max()),int(g.sampled.sum()),int(g.duplicate.sum())]
        for (a,r),g in pool.groupby(['arm','round'],sort=False)]))
    add('## Q5–Q8 · 独立获取、保留与消融')
    tags=['Initial','R1','A2','A3','B2','B3'];domains=['Zero','Mixed','All-correct','All Numina common K4','Omni','Omni high','Omni partial','Omni zero']
    add(tab(['区域','配对题数','K',*[t+' Avg / Pass' for t in tags]],[[d,int(cp(d,'Initial').n),int(cp(d,'Initial').k),*[pct(cp(d,t).avg)+' / '+pct(cp(d,t).passed) for t in tags]] for d in domains]))
    add(tab(['区域','A3 − Initial','B3 − Initial','A3 − R1','B3 − R1','B3 − A3'],[[d,*[pp(contrast(d,a,b)) for a,b in [('A3','Initial'),('B3','Initial'),('A3','R1'),('B3','R1'),('B3','A3')]]] for d in domains]))
    add(tab(['区域','检查点','全零','混合','全对','期望 G4 混合','平均长度','到达上限','可解析','可解析中准确率','新增混合题'],[
        [d,t,pct(r.zero),pct(r.mixed),pct(r.mastered),pct(r.expected_g4),f'{r.length:.0f}',pct(r.cap),pct(r.parseable),pct(r.conditional_accuracy),int(r.newly_mixed)]
        for d in ['Zero','Mixed','All-correct','Omni','Omni high'] for t in tags for r in [cp(d,t)]]))
    for dom,title in [('Zero','Q5 历史难题获取'),('Mixed','训练 Mixed 题'),('All-correct','Q6 训练集内保留'),('Omni','独立留出表现'),('Omni high','留出 High 组')]:
        a,b=cp(dom,'A3'),cp(dom,'B3')
        add(f'{title}：A 新解出 {int(a.acquired)}/{int(a.initial_unsolved)}、回退 {int(a.regressed)}/{int(a.initial_solved)}；B 新解出 {int(b.acquired)}/{int(b.initial_unsolved)}、回退 {int(b.regressed)}/{int(b.initial_solved)}。')
    for d in ('All-correct','Omni','Omni high'):
        x=contrast(d,'A3','R1')
        direction='下降' if x.upper95<0 else '上升' if x.lower95>0 else '差异方向未确定'
        add(f'无保留正则的 A 臂从 R1 到 R3 在 {d} 的准确率变化为 {pp(x)} pp，{direction}。')
    for dom,concept in [('All-correct','Q7 保留'),('Zero','Q8 获取')]:
        x=contrast(dom,'B3','A3');direction='B 高于 A' if x.lower95>0 else 'B 低于 A' if x.upper95<0 else '区间包含零，方向未确定'
        add(f'{concept}：{dom} 的 B−A 为 {pp(x)} pp；{direction}。')
    add('所有百分位区间基于 10,000 次按题配对重采样；相同题的所有响应和检查点共同保留。Omni 只使用六个检查点上全部 K 条均可判的题，未知保留在逐题文件。不同 K 的 Pass 单列，训练池总计仅在共同前四条上比较。历史 All-correct 的部分 Initial 正确轨迹同时构成保留正则的缓存，因此还应结合 Omni 与其 High 子集解释泛化。')
    add('五个训练后检查点的 54,000 条生成均已保存。CPU 提取器在一条长输出上超时后，复用了已落盘的评分，未评分的 Numina 分片由同一冻结验证器直接返回奖励和提取结果。逐条隔离超时，在一个已有的 128 响应分片上比对，四个评分字段全部相符。新增评估中 3 条 Zero 和 1 条 Mixed 回答最终评分未知，Omni 的 12 道未决参考题在每个检查点保留为未知。主表仅包含全部六个检查点均可评分的配对题。')
    q=readcsv('independent_question_metrics')
    coverage=q[~q.domain.eq('All Numina common K4')].groupby(['domain','checkpoint']).agg(pairs=('id','size'),matched=('matched','sum'),graded=('n_graded','sum'),planned=('k','sum'))
    add(tab(['独立评估','检查点','计划题','完整配对题','无法判定的响应'],[[d,t,int(g.pairs),int(g.matched),int(g.planned-g.graded)] for (d,t),g in coverage.iterrows() if g.graded<g.planned or g.matched<g.pairs]))
    if all(contrast('All-correct',t,'R1').upper95>=0 for t in ('A3','B3')):
        add('两臂从共享第一轮到末轮的训练集内保留指标均未观察到区间完全低于零的下降。本实验未建立 Retention KL 缓解训练集内遗忘的收益。')
    add('## Q9 · 梯度、损失与参数漂移')
    add(tab(['臂','目标','非空诊断批','加权梯度 L2 中位数','批内未加权损失中位数'],[[a,k,len(g),f'{g.weighted_gradient_l2.median():.4g}',f'{loss[(loss.arm==a)&(loss.objective==k)&(loss.examples>0)].mean_unweighted.median():.4g}'] for (a,k),g in grad.groupby(['arm','objective'])]))
    add(tab(['检查点','LoRA 参数相对初始的 L2','有效权重变化 Frobenius'],[[r.checkpoint,f'{r.adapter_drift_l2:.3f}',f'{r.effective_weight_change_frobenius:.3f}'] for r in dr.itertuples()]))
    add('诊断按预定批号对累积梯度作差，再跨设备求和，记录加权、裁剪前的各目标 L2。各向量可能相互抵消，不能将范数相加视作联合更新大小。保留项与 GRPO 内部 KL 在 loss_components.csv 中分开。')
    paired_grad=grad[grad.arm.eq('B')].pivot(index=['round','batch'],columns='objective',values='weighted_gradient_l2').dropna(subset=['RET','SFT'])
    ratio=paired_grad.loc[paired_grad.SFT.gt(0),'RET']/paired_grad.loc[paired_grad.SFT.gt(0),'SFT']
    if len(ratio):add(f'在 B 臂同时记录两项梯度的 {len(ratio)} 个诊断批，保留梯度与 SFT 梯度的范数比中位数为 {ratio.median():.3g}，四分位区间为 [{ratio.quantile(.25):.3g}, {ratio.quantile(.75):.3g}]。')
    add('## Q10 · 运行成本和局限')
    add(tab(['阶段','GPU 小时'],[[k,f'{g.gpu_hours.sum():.3f}'] for k,g in c.groupby('stage')]))
    add('完整规模已执行。计算集中在每轮当前学生的 16,000 次独立生成和长前缀上的全词表 OPSD；跨题保留增量依实际 SFT 和可用轨迹数而变化。每臂训练时间包含它自己的四卡采样、四卡反向和同步，公共第一轮仅计一次。独立推理按单卡分片计时，已有 Initial 推理不计新增成本。')
    cost=c[c.stage.eq('training')].groupby('tag').gpu_hours.sum()
    add(f'分叉后的 A 臂使用 {cost.get("formal-A",0):.2f} GPU 小时，B 臂使用 {cost.get("formal-B",0):.2f} GPU 小时。差值包含路由变化、生成长度与保留计算。')
    add('单种子下训练题收益和路由次数描述这一条训练轨迹；区间不涵盖换训练种子的变化。动态分叉后两臂的实际动作与数据暴露可能不同。只有 B−A 整体比较检验本设计中增加 retention KL 的综合效果，各动作的转移率不单独识别因果机制。')
    add('原始训练采样、随机种子与逐次评分保存在 formal/*/batches；独立推理与评分保存在 evaluation/，复用来源见 eval_sources.json。运行 bash reproduce.sh 由保存的结果重新生成表和图。')
    figures(v,p,ab,tr,loss,grad)
    atomic(OUT/'PHASE5A_KBAT_PILOT_REPORT.md','\n\n'.join(doc)+'\n')
if __name__=='__main__':main()
