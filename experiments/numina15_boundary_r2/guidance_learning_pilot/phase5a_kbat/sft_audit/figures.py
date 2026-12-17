from paths import *
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
def save(fig,name):
    for ext in ['pdf','png']:fig.savefig(A/'figures'/f'{name}.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)
def main():
    v=pd.read_csv(A/'demonstration_mismatch.csv')
    tags=['Initial','R1','A2','A3','B2','B3']
    fig,axes=plt.subplots(1,3,figsize=(12,3.6),sharey=True,layout='constrained')
    for ax,d in zip(axes,['Zero','Mixed','All-correct']):
        for src,off,c in [('student_draw',-.09,'#24658b'),('matched_reference',.09,'#bd672f')]:
            g=v[(v.domain==d)&(v.source==src)&v.subset.eq('correct')&v.metric.eq('tokens')].set_index('checkpoint').loc[tags]
            x=np.arange(6)+off;ax.vlines(x,g.p10,g.p90,color=c,alpha=.4);ax.vlines(x,g.q25,g.q75,color=c,lw=4);ax.scatter(x,g['median'],color=c,s=24,label=src.replace('_',' '))
        ax.set_xticks(range(6),tags,rotation=30);ax.set_title(d)
    axes[0].set_ylabel('Tokens (median, IQR, P10–P90)');axes[0].legend(fontsize=7);save(fig,'01_lengths')
    z=pd.read_csv(A/'gradient_scale_analysis.csv');r=pd.read_csv(A/'paired_ratios.csv')
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    for ax,groups,field in [(axes[0],z.groupby(['arm','objective']),'weighted_gradient_l2'),(axes[1],r.groupby(['arm','ratio']),'value')]:
        for j,((arm,obj),g) in enumerate(groups):
            y=g[field];ax.scatter(np.linspace(j-.13,j+.13,len(y)),y,s=9,alpha=.65);ax.plot([j-.2,j+.2],[y.median()]*2,color='k')
        ax.set_xticks(range(len(groups)),[' '.join(x) for x in groups.groups],rotation=55,ha='right');ax.set_yscale('log')
    axes[0].set_ylabel('Weighted gradient L2');axes[1].set_ylabel('Within-batch norm ratio');axes[1].axhline(1,ls=':',color='gray');save(fig,'02_gradient_scales')
    b=pd.read_csv(A/'behavior.csv')
    fig,axes=plt.subplots(1,3,figsize=(12,3.6),layout='constrained')
    for ax,m in zip(axes,['avg','parse','cap']):
        for d in ['Zero','Mixed','All-correct','Omni high','Omni']:
            g=b[b.domain==d].set_index('checkpoint')
            c=None
            for arm,ls in [('A','-'),('B','--')]:
                series=g.loc[['Initial','R1',arm+'2',arm+'3'],m]
                line,=ax.plot(range(4),100*series,marker='o',ls=ls,color=c,label=d if arm=='A' else None)
                c=line.get_color()
            ax.set_xticks(range(4),['Initial','R1','R2','R3'])
        ax.set_ylabel({'avg':'Response accuracy','parse':'Parseable','cap':'Length limit'}[m]+' (%)');ax.tick_params(axis='x',rotation=30)
    axes[-1].legend(fontsize=7);fig.suptitle('Solid: A (without retention KL)     Dashed: B (with retention KL)');save(fig,'03_behavior')
    f=pd.read_csv(A/'forgetting_decomposition.csv');fig,axes=plt.subplots(1,2,figsize=(9,3.6),sharey=True,layout='constrained')
    for ax,t in zip(axes,['A3','B3']):
        g=f[f.start.eq('R1')&f.end.eq(t)].set_index('domain').loc[['Zero','Mixed','All-correct','Omni','Omni high']];bot=np.zeros(len(g))
        for k in ['natural_parsed','natural_unparsed','capped_parsed','capped_unparsed']:
            y=100*g[k]/(g.stable_correct+g.correct_to_wrong);ax.bar(g.index,y,bottom=bot,label=k.replace('_',' '));bot+=y
        ax.set_title('Shared R1 → '+t);ax.tick_params(axis='x',rotation=25)
    axes[0].set_ylabel('Losses / previously correct draws (%)');axes[-1].legend(fontsize=7);save(fig,'04_forgetting')
    h=pd.read_csv(A/'repeated_sft_analysis.csv');fig,axes=plt.subplots(1,2,figsize=(8,3.6),sharey=True,layout='constrained')
    for ax,arm in zip(axes,'AB'):
        g=h[(h.domain=='All Numina common K4')&(h.arm==arm)&(h.end==arm+'3')].copy()
        gg=g.groupby('group')[['new_acquired','unsolved','regressed','solved']].sum()
        idx=np.arange(len(gg));ax.bar(idx-.18,100*gg.new_acquired/gg.unsolved,.36,label='New / R2 unsolved');ax.bar(idx+.18,100*gg.regressed/gg.solved,.36,label='Lost / R2 solved')
        ax.set_xticks(idx,gg.index);ax.set_title('Arm '+arm)
    axes[0].set_ylabel('R2 → R3 (%) · common K4');axes[1].legend(fontsize=7);save(fig,'05_exposure')
    g=pd.read_csv(A/'mismatch_acquisition.csv');fig,axes=plt.subplots(1,3,figsize=(10,3),layout='constrained')
    for ax,(f,gg) in zip(axes,g.groupby('feature')):
        p=gg.rate.to_numpy();n=gg.n.to_numpy();z=1.96;center=(p+z*z/(2*n))/(1+z*z/n);span=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
        ax.errorbar(range(1,5),100*p,yerr=[100*(p-center+span),100*(center+span-p)],fmt='o',capsize=3);ax.set_xticks(range(1,5));ax.set_xlabel('Feature quartile');ax.set_title(f.replace('_',' '))
    axes[0].set_ylabel('SFT Pass@16 (%) · Wilson 95% CI');save(fig,'06_mismatch_acquisition')
if __name__=='__main__':main()
