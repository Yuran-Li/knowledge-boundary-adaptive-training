from common4b import *
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def read(name):return pd.read_csv(OUT/(name+'.csv'))
def save(fig,name):
    for ext in ['pdf','png']:fig.savefig(OUT/'figures'/(name+'.'+ext),dpi=260,bbox_inches='tight')
    plt.close(fig)
def figures():
    z=read('zero_region_dynamics');t=read('question_level_trajectories');t=t[t.category!='incomplete'];contrast=read('transfer_vs_resampling')
    x=[0,25.6,51.2,76.8,100];colors=['#637a8c','#16877f','#dd9657'];blue='#336d96';red='#b35a38'
    plt.rcParams.update({'font.size':11,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    def axes():return plt.subplots(figsize=(7,4),layout='constrained')
    def xlabel(ax):ax.set_xlabel('Mixed training questions presented (%)');ax.set_xticks(x)
    fig,ax=axes();bottom=np.zeros(5)
    for key,c,label in zip(['all_zero','mixed','all_correct'],colors,['Zero (0/8)','Mixed (1–7/8)','All correct (8/8)']):
        h=z[key].values*100;ax.bar(x,h,bottom=bottom,width=12,color=c,label=label);bottom+=h
    xlabel(ax);ax.set_ylabel('Deferred questions (%)');ax.legend(frameon=False,ncol=3,fontsize=9);save(fig,'01_boundary_composition')
    fig,axs=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
    for ax,field,name in zip(axs,['avg','passed'],['Avg@8','Pass@8']):
        ax.plot(x,z[field]*100,'o-',color=blue);ax.axhline(100*z[field][0],ls=':',color='gray');xlabel(ax);ax.set_ylabel(name+' (%)')
    save(fig,'02_zero_performance')
    fig,ax=axes();ax.plot(x,100*z.new_mixed_rate,'o-',color=colors[1],label='Mixed (1–7/8)');ax.fill_between(x,100*z.new_mixed_rate_lo,100*z.new_mixed_rate_hi,color=colors[1],alpha=.16)
    ax.plot(x,100*z.acquisition,'x--',color=red,label='Any success');xlabel(ax);ax.set_ylabel('Share of fresh Initial 0/8 (%)');ax.legend(frameon=False);save(fig,'03_zero_transitions')
    fig,ax=axes();c=contrast[(contrast.cohort=='all500')&(contrast.repeat=='InitialA')&(contrast.outcome=='acquisition')].set_index('checkpoint').loc[[f'step{s}' for s in STEPS[1:]]]
    ax.fill_between(x[1:],100*c.resample_lo,100*c.resample_hi,color='gray',alpha=.15)
    ax.plot(x[1:],100*c.resampling_change,'--',color='gray',label='Frozen Initial, new seeds')
    ax.plot(x[1:],100*c.post_change,'o-',color=blue,label='Mixed-only RLVR');ax.vlines(x[1:],100*c.post_lo,100*c.post_hi,color=blue)
    xlabel(ax);ax.set_ylabel('Fresh Initial failures solved (%)');ax.legend(frameon=False);save(fig,'04_recovery_vs_resampling')
    fig,ax=axes();ax.plot(x,z.cumulative,'o--',color=red,label='Ever solved');ax.plot(x,z.solvable,'o-',color=blue,label='Currently solved')
    xlabel(ax);ax.set_ylabel('Deferred questions');ax.legend(frameon=False);save(fig,'05_current_and_cumulative')
    fig,ax=axes();idx=t.sort_values(['category','first_positive','max_avg','id']).index;arr=t.loc[idx,[f'avg_{s}' for s in STEPS]].to_numpy()
    im=ax.imshow(arr,aspect='auto',interpolation='nearest',cmap='viridis',vmin=0,vmax=1)
    ax.set_xticks(range(5),['Initial','256','512','768','1,000']);ax.set_xlabel('Mixed training questions presented');ax.set_ylabel('Deferred questions sorted by observed trajectory');fig.colorbar(im,ax=ax,label='Independent Avg@8');save(fig,'06_trajectory_heatmap')
    f=read('natural_recovery_features');f=f[(f.cohort=='fresh_zero')&(f.outcome=='final_solvable')].sort_values('estimate')
    fig,ax=plt.subplots(figsize=(7,7),layout='constrained');y=np.arange(len(f));ax.axvline(.5,color='gray',ls=':');ax.hlines(y,f.lower95,f.upper95,color=blue)
    ax.scatter(f.estimate,y,s=21,color=blue);ax.set_yticks(y,[s.replace('_',' ') for s in f.feature],fontsize=9);ax.set_xlabel('AUROC for final recovery (95% question bootstrap interval)');save(fig,'07_recovery_features')
    m=read('acquisition_overlap_methods');m=m[(m.kind=='intersection')&(m.comparison=='shared_phase1c')&(m.half=='A')].copy()
    m=m[m[['SFT','OPSD','RLVR']].eq(True).any(axis=1)].sort_values('count')
    labs=[' + '.join(name for name in ['SFT','OPSD','RLVR'] if row[name]==True) for _,row in m.iterrows()]
    fig,ax=axes();bars=ax.barh(labs,m['count'],color=blue);ax.bar_label(bars,padding=4);ax.margins(x=.18);ax.set_xlabel('Exclusive acquisition combinations (questions)');save(fig,'08_acquisition_overlap')
if __name__=='__main__':figures()
