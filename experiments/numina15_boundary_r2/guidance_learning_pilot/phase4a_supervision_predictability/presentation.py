"""Tables and figures from the final saved analysis outputs."""
from features import *
from associations import limits
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
NAMES=dict(question_tokens='Question length',reference_tokens='Reference length',initial_length='Initial output length',truncation='Truncation rate',
           parseable='Parseable rate',dominant='Dominant answer share',distinct='Distinct answers',pair_agreement='Pair agreement',
           answer_entropy='Answer entropy',equivalence_entropy='Equivalence entropy',c0_avg='C0 Avg@8',relation_avg='Relation Avg@8',
           relation_pass='Relation Pass@8',relation_gain='Relation gain',reference_nll='Reference NLL',early_entropy='Early token entropy',
           overall_entropy='Full token entropy',entropy_ratio='Early/full entropy ratio',opsd_gain='OPSD gain',sft_gain='SFT gain',
           advantage='SFT − OPSD',**{'group_'+g:'Group '+g for g in ['A','B1','B2','C']})
COLORS=['#315d80','#cb643c','#27947b','#888888']
EXHIBIT=['dominant','answer_entropy','relation_avg','reference_nll','early_entropy','entropy_ratio']
def read(name):return pd.read_csv(OUT/(name+'.csv'))
def save(fig,name):
    for ext in ['pdf','png']:fig.savefig(OUT/'figures'/(name+'.'+ext),dpi=240,bbox_inches='tight')
    plt.close(fig)
def make_figs(p,aa,ss,sel):
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(9,3.8),layout='constrained')
    for ax,kind,title in zip(axes,['acquisition','mixed_reward'],['Question-only acquisition','New fixed-G8 mixed rewards']):
        a=read(kind+'_overlap').set_index('group').loc['overall']
        v=np.array([[a['Neither'],a['SFT-only']],[a['OPSD-only'],a['Both']]],int)
        ax.imshow(v,cmap='Blues',vmin=0,vmax=300)
        for (i,j),n in np.ndenumerate(v):ax.text(j,i,f'{n}\n{100*n/len(p):.1f}%',ha='center',va='center',color='white' if n>170 else 'black')
        ax.set_xticks([0,1],['SFT no','SFT yes']);ax.set_yticks([0,1],['OPSD no','OPSD yes']);ax.set_title(title)
    save(fig,'01_overlap')
    fig,axes=plt.subplots(2,3,figsize=(12,6),layout='constrained')
    for ax,feat in zip(axes.flat,EXHIBIT):
        for k,group in enumerate(LABELS):
            v=p.loc[p.acquisition_class==group,feat].dropna();rng=np.random.default_rng(42)
            ax.scatter(k+rng.uniform(-.17,.17,len(v)),v,s=6,color=COLORS[k],alpha=.28)
            if len(v):ax.plot([k-.22,k+.22],[v.median()]*2,color='black',lw=2)
        ax.set_xticks(range(4),LABELS,rotation=20);ax.set_title(NAMES[feat])
    save(fig,'02_acquisition_feature_distributions')
    a=aa[(aa.cohort=='primary414')&aa.outcome.isin(CONT)].pivot(index='feature',columns='outcome',values='value').loc[BASIC+ANSWER+REL+FORWARD,CONT]
    fig,ax=plt.subplots(figsize=(6,8.5),layout='constrained')
    im=ax.imshow(a,aspect='auto',cmap='RdBu_r',vmin=-.5,vmax=.5)
    for (i,j),v in np.ndenumerate(a.values):ax.text(j,i,f'{v:.2f}',ha='center',va='center',fontsize=8)
    ax.set_yticks(range(len(a)),[NAMES[k] for k in a.index]);ax.set_xticks(range(3),[NAMES[c] for c in CONT]);fig.colorbar(im,ax=ax,label='Spearman ρ')
    save(fig,'03_associations')
    for mode,name in [('gain','04_gain_by_bin'),('advantage','05_advantage_by_bin')]:
        fig,axes=plt.subplots(2,3,figsize=(12,6.5),layout='constrained')
        for ax,feat in zip(axes.flat,EXHIBIT):
            g=ss[(ss.cohort=='primary414')&(ss.feature==feat)].sort_values('bin')
            for metric,color,offset in ([('sft_gain',COLORS[1],-.05),('opsd_gain',COLORS[0],.05)] if mode=='gain' else [('advantage',COLORS[2],0)]):
                x=g.bin+offset
                ax.plot(x,g[metric]*100,'o-',ms=4,label=NAMES[metric],color=color)
                ax.vlines(x,g[metric+'_lo']*100,g[metric+'_hi']*100,color=color)
            ax.axhline(0,color='gray',lw=.7);ax.set_xticks(g.bin,[f'{j}\n(n={n})' for j,n in zip(g.bin,g.n)],fontsize=8)
            ax.set_title(NAMES[feat]);ax.set_ylabel('Gain (pp)');ax.set_xlabel('Feature bin, low → high')
        axes[0,0].legend(fontsize=8);save(fig,name)
    fig,axes=plt.subplots(1,3,figsize=(12.5,3.8),layout='constrained')
    for ax,metric,title in zip(axes,['avg','pass','fixed_mixed'],['Avg@16','Pass@16','Mixed fixed G8 groups']):
        for policy,style,color in [('Oracle','--','#555555'),('Model D','-','#2779a5'),('Random',':','#c05234'),('All SFT','-.','#bc842c'),('All OPSD','-.','#159283')]:
            z=sel[(sel.cohort=='primary414')&(sel.policy==policy)&(sel.metric==metric)]
            ax.plot(z.budget*100,z.estimate*100,style,color=color,label=policy,marker='o',ms=3)
        ax.set_xlabel('SFT budget (%)');ax.set_ylabel(title+' (%)');ax.grid(axis='y',alpha=.18)
    axes[0].legend(fontsize=8);save(fig,'06_budget_curves')

def extras(df,cols):
    result=[];rr=[]
    for label,d in cohorts(df).items():
        if label.startswith('primary'):
            a=d[d.acquisition_class=='SFT-only'];b=d[d.opsd_acquired==1]
            for c in cols:
                x=a[c].dropna().values;y=b[c].dropna().values
                rng=np.random.default_rng(42)
                dif=x[rng.integers(len(x),size=(10000,len(x)))].mean(1)-y[rng.integers(len(y),size=(10000,len(y)))].mean(1)
                lo,hi=limits(dif)
                result.append(dict(cohort=label,feature=c,n_sft_only=len(x),n_opsd_acquired=len(y),sft_mean=x.mean(),opsd_mean=y.mean(),difference=x.mean()-y.mean(),lower95=lo,upper95=hi))
        for group,z in [('overall',d),*d.groupby('group')]:
            for arm in ARMS:
                rr.append(dict(cohort=label,group=group,n=len(z),arm=arm,**{k:z[arm+'_'+k].mean() for k in ('avg','pass','fixed_mixed','expected_g4','expected_g8')}))
    pd.DataFrame(result).to_csv(OUT/'sft_only_vs_opsd_acquired.csv',index=False)
    pd.DataFrame(rr).to_csv(OUT/'reward_availability.csv',index=False)
