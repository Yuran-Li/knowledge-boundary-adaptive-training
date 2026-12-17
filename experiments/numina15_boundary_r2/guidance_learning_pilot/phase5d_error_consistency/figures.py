from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter,MaxNLocator
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from textwrap import fill
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'axes.edgecolor':'black','axes.labelcolor':'black','xtick.color':'black','ytick.color':'black','axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.75,'pdf.fonttype':42,'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white','legend.frameon':False,'legend.fontsize':8})
blue='#22588C';orange='#BB551B';teal='#087469';grey='#60666B'
F=Path('figures');F.mkdir(exist_ok=True)
def save(fig,k,caption):
    fig.tight_layout(pad=.8,w_pad=1.45)
    fig.canvas.draw()
    fig.text(.025,-.018,fill(caption,width=int(fig.get_size_inches()[0]*16.4)),va='top',ha='left',fontsize=8,linespacing=1.3)
    for ext in ['pdf','png']:fig.savefig(F/f'fig{k}.{ext}',bbox_inches='tight',pad_inches=.09,dpi=330)
    plt.close(fig)
def bars(ax,values,lo,hi,idx,color,marker,label=None):
    ax.vlines(idx,np.asarray(lo)*100,np.asarray(hi)*100,color=color,lw=1.35)
    ax.scatter(idx,100*np.array(values),color=color,marker=marker,s=25,zorder=4,label=label)
def grid(ax):
    ax.grid(axis='y',lw=.5,color='#dddddd');ax.set_axisbelow(True);ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
def bounds(t):
    def val(x):return f'{x:.2f}' if 0<x<1 else f'{x:.0f}'
    return [(val(r.xmin) if r.xmin==r.xmax else val(r.xmin)+'–'+val(r.xmax))+'\nn='+str(r.n) for r in t.itertuples()]
def figures():
    s=pd.read_csv('strata.csv')
    def cut(c,f,e):return s[(s.cohort==c)&(s.feature==f)&(s.endpoint==e)].sort_values('quartile')
    h=cut('C1','I_pair','R1');fig,ax=plt.subplots(figsize=(6.7,3.05));ix=np.arange(len(h))
    for j,(v,col,sym,label) in enumerate([('R1_avg',blue,'o','Avg@8'),('R1_pass',orange,'s','Pass@8'),('R1_mixed',teal,'^','Mixed G8')]):
        bars(ax,h[v],h[v+'_lo'],h[v+'_hi'],ix+(j-1)*.16,col,sym,label)
    ax.set(xticks=ix,xticklabels=bounds(h),xlabel='Initial wrong-answer pair agreement',ylabel='Independent R1 outcome (%)',xlim=(-.5,len(h)-.5))
    grid(ax);ax.set_ylim(0,ax.get_ylim()[1]*1.08);ax.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,1.0))
    save(fig,1,'Cohort 1. Equal values stay together in rank bins. Lines show 95% question-bootstrap intervals. Mixed means 1–7 successes out of 8.')
    for num,c,f,title in [(2,'C1','I_pair','Initial wrong-answer pair agreement'),(4,'C2','persistence','Initial–R1 wrong-answer persistence')]:
        h=cut(c,f,'avg3');ix=np.arange(len(h));fig,axs=plt.subplots(1,2,figsize=(7.55,3.26))
        for j,(v,col,sym,label) in enumerate([('A',orange,'o','A3 · SFT escalation'),('C',blue,'s','C3 · continued OPSD')]):
            bars(axs[0],h[v],h[v+'_lo'],h[v+'_hi'],ix+(j-.5)*.19,col,sym,label)
        axs[0].legend(loc='lower center',bbox_to_anchor=(.5,1.0),ncol=2,columnspacing=.7,handletextpad=.25)
        axs[0].set_ylabel('Avg@8 (%)');axs[0].set_ylim(0,axs[0].get_ylim()[1]*1.08)
        bars(axs[1],h.delta,h.delta_lo,h.delta_hi,ix,teal,'D')
        axs[1].axhline(0,lw=.85,color='black');axs[1].set_ylabel('A3 − C3 Avg@8 (pp)')
        for ax in axs:
            grid(ax);ax.set(xticks=ix,xticklabels=bounds(h),xlim=(-.46,len(h)-.54));ax.tick_params(axis='x',labelsize=7.4)
        fig.supxlabel(title,fontsize=9)
        save(fig,num,'Cohort '+c[-1]+'. Matched problems within each rank bin. Bars are paired 95% bootstrap intervals. The right panel compares full training policies. Positive values favor A3.')
    t=pd.read_csv('error_transition_analysis.csv').query("cohort=='C2'").set_index('transition')
    fig,(ax,ax2)=plt.subplots(1,2,figsize=(7.45,3.14),gridspec_kw={'width_ratios':[1.28,1]})
    labels=['Stable same','Stable switch','Dispersed after','Concentrated after','Dispersed both','Insufficient']
    a=t.reindex(labels).fillna({'total':0,'n':0})
    yi=np.arange(len(a))
    ax.barh(yi,a.total,color=[blue,orange,teal,grey,'#769DBC','#BABFC1'],height=.61)
    ax.set(yticks=yi,yticklabels=['Same majority','New majority','Majority → diffuse','Diffuse → majority','Diffuse both','Insufficient'],xlabel='Questions',xlim=(0,max(a.total)*1.2))
    for j,n in enumerate(a.total):ax.text(n+max(a.total)*.02,j,str(int(n)),va='center',fontsize=8)
    ax2.axvline(0,color='black',lw=.8);ax2.hlines(yi,a.delta_avg3_lo*100,a.delta_avg3_hi*100,color=teal);ax2.scatter(a.delta_avg3*100,yi,color=teal,s=22)
    ax2.set(yticks=yi,yticklabels=['n='+str(int(n)) for n in a.n],xlabel='A3 − C3 Avg@8 (pp)')
    for q in [ax,ax2]:q.set_ylim(len(a)-.5,-.5);q.grid(axis='x',lw=.5,color='#dddddd');q.set_axisbelow(True)
    save(fig,3,f'Cohort 2 (n={int(a.total.sum())}). Majority requires >50% and at least two parsed errors at each checkpoint. Right panel uses paired scorable endpoints with 95% bootstrap intervals.')
    p=pd.read_csv('predictive_analysis.csv')
    fig,axes=plt.subplots(2,2,figsize=(7.6,5.15))
    for r,sets in enumerate([[('primary',blue,'o'),('observed',orange,'s')],[('supplement',teal,'D')]]):
        for j,(tag,col,sym) in enumerate(sets):
            h=p[p.subset==tag].copy();x=np.arange(5)+((j-.5)*.14 if r==0 else 0.)
            label={'primary':'All','observed':'Both N ≥ 2','supplement':'Proxy comparison'}[tag]+f' (n={int(h.n.iloc[0])})'
            for ax,k in zip(axes[r],['rho','d_rho']):
                ax.vlines(x,h[k+'_lo'],h[k+'_hi'],color=col,lw=1.2);ax.scatter(x,h[k],color=col,s=23,marker=sym,label=label)
        for j,ax in enumerate(axes[r]):
            ticks=['M0','M1','M2','M3','M4'] if r==0 else ['B0','B1','B2','Prop.','Ext.']
            grid(ax);ax.axhline(0,lw=.75,c='black');ax.set(xticks=np.arange(j,5),xticklabels=ticks[j:],ylabel=['Out-of-fold Spearman ρ','Change in ρ vs prior model'][j]);ax.set_xlim(j-.4,4.4)
        axes[r,0].legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,1.0))
    save(fig,5,'Cohort 2. Upper row adds Initial agreement, R1 agreement, persistence and transitions in order. Lower row adds static signals, ROUGE-L, persistence and transitions. Paired 95% intervals hold out-of-fold predictions fixed.')
    r=pd.read_csv('robustness_analysis.csv')
    fig,axs=plt.subplots(1,2,figsize=(7.65,3.54),gridspec_kw={'width_ratios':[1,1.4]})
    ax,ax2=axs;h=r[(r.section=='reference')&(r.variant=='C2')].set_index('feature').loc[['persistence','jsd','mode_retention']]
    for j,(k,col,sym,lab) in enumerate([('reference',grey,'s','Historical → fresh'),('feature_mean',teal,'o','Fresh → R1')]):
        x=np.arange(3)+(j-.5)*.18;ax.vlines(x,h[k+'_lo'],h[k+'_hi'],color=col);ax.scatter(x,h[k],color=col,marker=sym,label=lab,s=22)
    grid(ax);ax.set(xticks=range(3),xticklabels=['Persistence','JSD','Mode freq.'],ylim=(0,1),ylabel='Mean value');ax.tick_params(axis='x',labelsize=7.5);ax.legend(loc='upper center',fontsize=7.5)
    rr=r[(r.section=='sensitivity')&r.feature.str.endswith('persistence')&r.variant.isin(['N>=1','N>=2','N>=4','N>=6','N>=8','raw','natural','equal4','boxed'])]
    names={'raw':'Raw','equal4':'Fixed 4','natural':'Stop only','boxed':'Box present'}
    y=np.arange(len(rr));ax2.axvline(0,c='black',lw=.75);ax2.hlines(y,rr.rho_lo,rr.rho_hi,color=teal);ax2.scatter(rr.rho,y,c=teal,s=22)
    ax2.set(yticks=y,yticklabels=[names.get(q.variant,q.variant.replace('>=',' ≥ '))+f'  ({int(q.n)})' for q in rr.itertuples()],xlabel='ρ with A3 − C3 Avg@8');ax2.tick_params(axis='y',labelsize=8);ax2.invert_yaxis()
    save(fig,6,f'Cohort 2. Left uses the same {int(h.n.iloc[0])} questions with three observed error distributions. JSD is in nats. Right shows matched sample sizes. Lines are 95% question-bootstrap intervals.')
if __name__=='__main__':figures()
