"""Reduce compact per-prefix receipts. Question means within a batch, then batch means."""
from prepare import *
import pandas as pd,numpy as np, math,itertools
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140})
R=C/'receipts';M=load(C/'replay_manifest.json');alphas=M['alphas']
def csv(name,rows):
    f=pd.DataFrame(rows);f.to_csv(C/(name+'.csv'),index=False);return f
def tab(cols,rows):
    return '\n'.join('| '+' | '.join(map(str,r))+' |' for r in [cols,['---']*len(cols),*rows])
def figures(m,g,p):
    F=C/'figures';F.mkdir(exist_ok=True)
    def save(fig,name):
        for ext in ['pdf','png']:fig.savefig(F/(name+'.'+ext),bbox_inches='tight',dpi=320)
        plt.close(fig)
    cs={.1:'#11796c',1:'#bc4733',0:'#385080'}
    fig,ax=plt.subplots(figsize=(4.8,3))
    for key,h in m.groupby('key'):
        h=h[h.alpha>0]
        ax.plot(h.G_demo,h.D_old*1e3,color='.72',lw=.8,zorder=1)
    for (arm,a),h in m[m.alpha>0].groupby(['arm','alpha']):
        ax.scatter(h.G_demo,h.D_old*1e3,c=cs[a],marker='o' if arm=='A' else '^',label=f'{arm}, α={a:g}',s=30,zorder=2)
    ax.axhline(0,color='.4',lw=.6);ax.set(xlabel='Demonstration gain (nats/token)',ylabel='Correct NLL change (×10⁻³)');ax.legend(ncol=2,fontsize=7)
    save(fig,'01_tradeoff')
    fig,axs=plt.subplots(1,2,figsize=(6.4,2.6),layout='constrained')
    for ax,k,y in zip(axs,['G_demo','D_old'],['Demonstration gain','Correct NLL change']):
        for _,h in m.groupby('key'):ax.plot(range(3),h.sort_values('alpha')[k],color='#91a4bb',alpha=.75,lw=.8)
        ax.plot(range(3),m.groupby('alpha')[k].mean(),'-o',color='#172c4b',lw=2,ms=4)
        ax.axhline(0,color='.4',lw=.5);ax.set(xticks=[0,1,2],xticklabels=['0','0.1','1'],xlabel='SFT coefficient α',ylabel=y+' (nats/token)')
    save(fig,'02_strength')
    order=['SFT','RLVR','OPSD','RET','old'];h=g.pivot_table(index='left',columns='right',values='cosine').reindex(index=order,columns=order)
    fig,ax=plt.subplots(figsize=(4,3.4))
    v=np.nanmax(abs(h.values[~np.eye(len(h),dtype=bool)]));v=max(.01,v)
    im=ax.imshow(h,cmap='RdBu',vmin=-v,vmax=v)
    for i,j in itertools.product(range(len(h)),repeat=2):
        z=h.iloc[i,j];ax.text(j,i,'—' if pd.isna(z) else f'{z:.3f}',ha='center',va='center',color='white' if abs(z)>v*.62 else 'black',fontsize=8)
    ax.set(xticks=range(5),yticks=range(5),xticklabels=order,yticklabels=order);fig.colorbar(im,ax=ax,shrink=.78,label='Mean cosine (off-diagonal scale)')
    save(fig,'03_alignment')
    fig,ax=plt.subplots(figsize=(5.3,2.9));keys=sorted(m.key.unique());x=np.arange(len(keys))
    for i,a in enumerate([.1,1.]):
        ax.bar(x+(i-.5)*.38,m[m.alpha==a].set_index('key').loc[keys,'D_old']*1000,width=.37,color=cs[a],label=f'α={a:g}')
    ax.axhline(0,color='k',lw=.6);ax.set(xticks=x,xticklabels=keys,ylabel='Correct NLL change (×10⁻³)');ax.tick_params(axis='x',labelrotation=35);ax.legend(ncol=2)
    save(fig,'04_batches')
    fig,axs=plt.subplots(1,2,figsize=(6.7,2.8),layout='constrained')
    for ax,k,y in zip(axs,['delta','kl0'],['NLL change vs α=0','KL(α=0 ‖ α)']):
        for a in [.1,1.]:
            z=p[(p.kind=='correct')&(p.alpha==a)].groupby(['key','segment','id'])[k].mean().groupby('segment').mean().reindex(['early','middle','final','box','eos'])
            ax.plot(z.index,z.values*1000,'o-',lw=1.4,ms=4,color=cs[a],label=f'α={a:g}')
        ax.set_ylabel(y+' (×10⁻³)');ax.tick_params(axis='x',labelrotation=30);ax.axhline(0,color='.4',lw=.6);ax.legend()
    save(fig,'05_position')
    fig,ax=plt.subplots(figsize=(4,3.2))
    for a in [.1,1.]:
        h=m[m.alpha==a];ax.scatter(h.old_dot_delta*1000,h.D_old*1000,color=cs[a],label=f'α={a:g}')
    x=m[['old_dot_delta','D_old']].values*1000;lims=[x.min(),x.max()];ax.plot(lims,lims,'--',lw=.8,c='.45')
    ax.set(xlabel='First-order ΔNLL (×10⁻³)',ylabel='Observed ΔNLL (×10⁻³)');ax.legend()
    save(fig,'06_prediction')
def main():
    vals=[];disp=[];gram=[];raw=[];tim=[];skip=[]
    for s in M['specs']:
        key=s['key'];o=load(R/(key+'.json'));meta=dict(key=key,arm=s['arm'],rnd=s['rnd'],state=s['pre'])
        tim.append(dict(key=key,seconds=o['seconds'],gpu_hours=o['seconds']*4/3600,peak_bytes=o.get('peak')))
        if 'skipped' in o:
            skip.append(key)
            if 'chain' in o:
                vals.append(dict(**{k:x for k,x in o['chain'][-1].items() if k!='components'},step='chain check for '+key,classification='excluded: hash mismatch'))
            else:
                diag=o['diagnostic'];first=R/(key+'-first-failure.json')
                if first.exists():vals.append(dict(**load(first),step='failed validation',classification='excluded: norm error'))
                vals.append(dict(**diag,step='diagnostic only' if first.exists() else 'failed validation',classification='excluded: norm error'))
            continue
        v=o['validation'];assert v['pre']==s['pre']
        vals.append(dict(**{k:x for k,x in v.items() if k!='components'},step='historical',classification='bitwise' if v['post_exact'] else 'exact pre-state, numerical replay'))
        G=o['gram']
        for k,g in G.items():
            for l,z in g.items():
                assert np.isclose(z,G[l][k]);norm=math.sqrt(G[k][k]);nl=math.sqrt(G[l][l])
                gram.append(dict(**meta,left=k,right=l,dot=z,norm=norm,other_norm=nl,cosine=z/(norm*nl) if norm*nl else np.nan,projection_joint=G[k]['joint']/math.sqrt(G['joint']['joint'])))
        for u in o['displacement']:disp.append(dict(**meta,**u,pred_G=-u['SFT_dot_delta']*s['active']/list(s['actions'].values()).count('SFT')))
        for r in o['records']:
            for segment,(n,pre,x0,x1,x2,k0,k1,k2,l0,l1,l2) in r['segments'].items():
                for a,nll,kp,kz in zip(alphas,[x0,x1,x2],[k0,k1,k2],[l0,l1,l2]):
                    raw.append(dict(**meta,**{k:x for k,x in r.items() if k!='segments'},segment=segment,tokens=n,alpha=a,nll_pre=pre,nll=nll,change=nll-pre,delta=nll-x0,kl_pre=kp,kl0=kz))
    check=load(R/'validation.json')
    validation=csv('replay_validation',vals+[dict(**r,step='direct CE',rank_sum_error=check['rank_sum_error']) for r in check['checks']])
    u=csv('adamw_displacement',disp);g=csv('gradient_gram_matrix',gram)
    align=csv('gradient_alignment',g.groupby(['left','right'],as_index=False).agg(n=('cosine','count'),mean=('cosine','mean'),median=('cosine','median'),negative_fraction=('cosine',lambda x:(x<0).mean()),mean_norm=('norm','mean'),projection_joint=('projection_joint','mean')))
    costs=[load(f) for f in R.glob('cost-*.json')]
    csv('compute_costs',[dict(scope='batch',**v) for v in tim]+[dict(scope='run incl startup',gpu_hours=o['seconds']*len(o['devices'])/3600,**o) for o in costs])
    p=csv('token_position_analysis',raw);x=p[p.segment=='all'].copy()
    assert x[x.kind=='correct'].groupby(['key','alpha']).id.nunique().eq(24).all()
    de=x[x.kind=='demo'].copy();de['G_demo']=-de.delta;csv('demonstration_fitting',de)
    au=x[x.kind!='demo'].copy();au['D_old']=au.delta.where(au.kind=='correct');csv('autonomous_interference',au)
    q=csv('question_metrics',x.groupby(['key','alpha','id','domain','kind'],as_index=False)[['nll_pre','nll','change','delta','kl_pre','kl0']].mean())
    margin=q[q.kind!='demo'].pivot(index=['key','alpha','id','domain'],columns='kind',values=['nll','delta','nll_pre']).dropna()
    mp=csv('preference',(pd.DataFrame({k:margin[f,'wrong']-margin[f,'correct'] for k,f in [('M','nll'),('change_vs_0','delta'),('M_pre','nll_pre')]})).reset_index())
    qr=q[q.kind=='correct'];idx=['key','alpha']
    means=qr.groupby(idx).agg(D_old=('delta','mean'),absolute_old=('change','mean'),KL_pre=('kl_pre','mean'),KL_0=('kl0','mean'))
    means=means.join(de.groupby(idx).agg(G_demo=('G_demo','mean'),absolute_demo=('change','mean'))).join(mp.groupby(idx).change_vs_0.mean().rename('delta_M'))
    m=csv('counterfactual_metrics',u.merge(means.reset_index(),on=idx,validate='1:1').sort_values(idx))
    stats=[]
    for unit,frame in [('trajectory',au[au.kind=='correct']),('question',qr)]:
        for scope in ['all','All-correct','Mixed','Zero']+(['Initial','R1'] if unit=='trajectory' else []):
            z=frame if scope=='all' else frame[frame.source==scope] if scope in ['Initial','R1'] else frame[frame.domain==scope]
            for (key,a),h in z.groupby(idx):
                v=h.delta;stats.append(dict(unit=unit,scope=scope,key=key,alpha=a,n=len(h),mean=v.mean(),positive=(v>0).mean(),**{f'p{pct}':v.quantile(pct/100) for pct in [5,25,50,75,95]}))
    st=csv('interference_distribution',stats)
    out=[]
    for key,h in m.groupby('key'):
        xx,yy=h.set_index('alpha').loc[.1],h.set_index('alpha').loc[1.]
        r=dict(key=key)
        for var in ['G_demo','D_old','delta_M','KL_0','delta_norm']:
            r[var+'_diff']=xx[var]-yy[var]
            if var in ['G_demo','D_old']:r[var+'_ratio']=xx[var]/yy[var] if yy[var]>1e-4 and xx[var]>0 else np.nan
        out.append(r)
    ratios=csv('strength_comparison',out)
    from sensitivity import resample
    csv('paired_sensitivity',resample(m,qr,mp))
    figures(m,g,p)
    report(m,g,p,align,st,validation,ratios,check,costs,skip,mp,qr)
    d.dump(C/'completion.json',dict(n_batches=int(m.key.nunique()),n_branches=len(m),n_candidates=len(M["specs"]),excluded=skip,states=int(u.state.nunique()),sha=d.base.digest(C/'PHASE5C_SFT_MECHANISM_REPORT.md')))

def report(m,g,p,align,st,val,ratios,check,costs,skip,mp,qr):
    def fmt(x):return '—' if pd.isna(x) else f'{x:.6g}'
    def render(h,names):
        return tab(names,[[fmt(x) if isinstance(x,(float,np.floating)) else x for x in row] for row in h[names].itertuples(index=False,name=None)])
    n=m.key.nunique();u=m.state.nunique()
    z=m[m.alpha==1];w=m[m.alpha==.1];h=val[val.step=='historical'];a=align[(align.left=='SFT') & (~align.right.isin(['joint','SFT']))]
    means=m.groupby('alpha').mean(numeric_only=True)
    one=means.loc[1];small=means.loc[.1]
    nneg=int((z.old_dot_delta>0).sum());npos=int((z.D_old>0).sum())
    lines=['# Phase 5C · SFT 单步受控重放','## 识别范围与主要结果',
    f'共 {n} 个历史批次，{u} 个不同更新前权重状态。A251 与 B251 共享 R1，但实际回答、奖励与动作不同。后续状态来自同一训练链，不能假定相互独立。逐批配对，题内正确轨迹等权、题间等权，最后批间等权。样本很少，以描述性对照为主，不把重复测量当作独立干预。未纳入的批次为 {"、".join(skip) or "无"}。',
    f'α=1 相对 α=0 的平均示范收益为 {fmt(one.G_demo)}，正确自主轨迹 NLL 差为 {fmt(one.D_old)} nats/token。{npos}/{n} 批 D_old 为正，{int(((z.D_old>0)&(z.G_demo>0)).sum())}/{n} 批同时出现示范拟合改善与正确轨迹概率下降。α=0.1 的对应数值为 {fmt(small.G_demo)} 与 {fmt(small.D_old)}。同题偏好差分别为 {fmt(one.delta_M)}、{fmt(small.delta_M)}。',
    '## 状态、梯度与历史验证',
    '按归档可恢复性和共现动作预先选批，覆盖 A2/A3/B2/B3。直接恢复完整 AdamW、LoRA、RNG、顺序和训练历史。B253 只在 251、252 的历史更新均逐位复现时启用。每支恢复同一前态，复用原四 rank 的 RLVR、OPSD 本地梯度累加结果及该处 RNG，再以实际系数运行 SFT、RET 和全局 SUM、裁剪与 AdamW。零系数保持分母、路由和 RET。g_old 从未进入优化器。所有临时更新均丢弃。',
    '真实长短示范按 prompt 全掩码、首标签对齐至 prompt 末位 logits，保留原始结束标记及后续换行。生产分块 CE 对照整序列移位 CE，另比对 FP32 局部切片。日志容差为 '+str(M['tolerances'])+'。四卡 SUM（rank 0 载入独立 CE 梯度，其他 rank 为零）与本地分块 CE 的联合相对误差 '+fmt(check['rank_sum_error'])+'。',
    render(val[val.step=='direct CE'],['response_tokens','weight','loss','direct','ce_error','logit_error','rel_grad','fp32_error']),
    f'更新前 SHA 全部吻合。更新后与历史下一批 adapter SHA 完全一致 {int(h.post_exact.sum())}/{n}。相同前后张量意味着相同的实际 LoRA 位移。未匹配 SHA 时仅可比较历史标量，原中间张量和 moments 未单独保存，不能报告逐元素历史位移误差。完整哈希与各目标损失见 receipts/。',
    render(h,['key','original_loss','loss','original_norm','grad_norm','original_clip','clip','post_exact']),
    '## 示范、正确轨迹与分布漂移',
    '固定种子 52026，每区 8 题，排除全部所选训练及 RET 题。Initial 与 R1 独立评估的自然结束轨迹，最多两条正确、另取一条可解析错误。按原 token（含 EOS）评分，无重新采样。该集合只代表已有成功轨迹，可能与其他历史训练步重叠。全词表按 128 token 分块。G_demo = NLL₀ − NLLα，D_old = NLLα − NLL₀。absolute 为更新后减更新前。KL_pre、KL_0 分别从更新前、α=0 指向当前分支。M 为同题正确与错误的平均每 token logp 差，ΔM 相对 α=0，配对题数 '+str(mp.id.nunique())+'。',
    render(means.reset_index(),['alpha','G_demo','absolute_demo','D_old','absolute_old','delta_M','KL_pre','KL_0','norm','delta_norm']),
    render(m[m.alpha>0],['key','alpha','G_demo','D_old','delta_M','KL_0','pred_G','old_dot_delta','delta_norm']),
    '各范围分布先逐批计算再平均，正值占比按轨迹或题目计算。逐批分位数、逐题明细见 interference_distribution.csv、question_metrics.csv。',
    render(st[st.alpha>0].groupby(['unit','scope','alpha'],as_index=False).mean(numeric_only=True),['unit','scope','alpha','n','mean','p5','p25','p50','p75','p95','positive']),
    '## 系数敏感性与真实 AdamW 位移',
    '逐批列出 α=0.1 减 1。仅在两者均为正且 α=1 分母超过 10⁻⁴ nats/token 时报告保留比例。该阈值用于避免小分母，未作显著性解释。',
    render(ratios,list(ratios.columns)),
    '联合梯度为 α=1 裁剪前全局梯度，投影为内积除联合范数。Gram 按生产累加器差分求各分量，再跨 rank 求和。负余弦仅说明两个梯度的一阶方向冲突。实际位移 uα 取优化器 step 之后减之前，δuα = uα − u₀。用 g_old·δuα 预测 D_old，用 −N/n_SFT × g_SFT·δuα 预测 G_demo。原始范数不能量化 AdamW 更新份额。',
    render(a,['left','right','n','mean','median','negative_fraction','mean_norm','projection_joint']),
    f'α=1 有 {nneg}/{n} 批预测损伤为正，预测与实测同号 {int(((z.old_dot_delta*z.D_old)>0).sum())}/{n}，平均绝对预测误差 {fmt((z.old_dot_delta-z.D_old).abs().mean())}。梯度与实际步长在 gradient_gram_matrix.csv 及 adamw_displacement.csv 中完整提供。',
    '## Retention KL 与位置',
    '固定 B 臂实际保留抽样和 n_SFT/N，再改变 α。A、B 对照同时受批次组成与历史轨迹差异影响，无法从这些批次单独识别 RET 的因果调节作用。',
    render(m[m.alpha>0].groupby(['arm','alpha'],as_index=False).mean(numeric_only=True),['arm','alpha','G_demo','D_old','delta_M','KL_0','delta_norm']),
    '按 token 序号分前 20%、中间 60%、末 20%，不推断语义阶段。末个可可靠定位的 boxed 区和 EOS 与上述段有重叠。下表为正确轨迹。',
    render(p[(p.kind=='correct')&(p.alpha>0)].groupby(['alpha','segment','key','id'],as_index=False)[['change','delta','kl_pre','kl0']].mean().groupby(['alpha','segment'],as_index=False).mean(numeric_only=True),['alpha','segment','change','delta','kl_pre','kl0']),
    '## 计算与复现',f'四卡 GPU 小时（含启动与失败尝试）共 {sum(o["seconds"]*len(o["devices"])/3600 for o in costs):.3f}。compute_costs.csv 的批次拆分与进程总量不可重复相加。bash reproduce.sh 用现有收据重新生成分析和图，prepare 模式复核冻结输入，run 模式只补未完成批次。']
    lines+=['## 配对敏感性分析','种子 52026，10,000 次重采样。按不同更新前权重分簇，A251、B251 同进同出，保留同批全部分支。D_old 和 ΔM 另在历史分区内按题抽样，同一批题用于所有状态。示范增益、参数位移和 KL 固定批内测量集。表中为批均值及重采样的 2.5% 与 97.5% 分位。状态少且来自关联的训练序列，这些区间仅表示对所选样本的敏感性。',render(pd.read_csv(C/'paired_sensitivity.csv'),['metric','contrast','mean','p025','p975'])]
    lines.append((C/'joint_evidence.md').read_text())
    lines+=['## 图表与数据','每幅图均提供矢量 PDF 和 320 dpi PNG。图 1 的连线连接同一批次的两种强度，图 2 的深色线为批间平均，图 3 各格的批次数见 gradient_alignment.csv。图 6 虚线表示预测等于实测。']
    for name,title in zip(['01_tradeoff','02_strength','03_alignment','04_batches','05_position','06_prediction'],['示范收益与自主轨迹 NLL','SFT 强度的配对变化','加权梯度余弦','逐批异质性','按 token 位置的漂移','一阶预测与实测']):
        lines.append(f'[{title}（PDF）](figures/{name}.pdf) · [PNG](figures/{name}.png)')
    extra=C/'interpretation.md'
    if extra.exists():lines.append(extra.read_text())
    d.atomic(C/'PHASE5C_SFT_MECHANISM_REPORT.md','\n\n'.join(lines)+'\n')
if __name__=='__main__':main()
