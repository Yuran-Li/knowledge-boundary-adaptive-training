from data import *
BASIC=['question_tokens','reference_tokens','initial_length','truncation','parseable']
ANSWER=['dominant','distinct','pair_agreement','answer_entropy','equivalence_entropy']
REL=['c0_avg','relation_avg','relation_pass','relation_gain']+['group_'+g for g in ('A','B1','B2','C')]
ENT=['early_entropy','overall_entropy','entropy_ratio']
FORWARD=['reference_nll',*ENT]
CONT=['opsd_gain','sft_gain','advantage']
BINARY=['opsd_acquired','sft_acquired','opsd_emerged','sft_emerged']
def get_frame(final):
    f=pd.read_csv(OUT/'cache/cpu_features.csv').set_index('id')
    for g in ('A','B1','B2','C'):f['group_'+g]=f.group.eq(g).astype(int)
    sem={}
    for file in (OUT/'cache').glob('equivalence_*.json'):
        for r in json.loads(file.read_text()):
            labs=[v for v in r['ids'] if v is not None]
            sem[r['problem_id']]=(len(labs),entropy(labs) if len(labs)>=2 else np.nan)
    if final:assert set(sem)==set(f.index)
    f=f.join(pd.DataFrame.from_dict(sem,orient='index',columns=['equivalence_draws','equivalence_entropy']))
    cols=BASIC+ANSWER+REL
    if final:
        forward={};stats=[]
        for path in (OUT/'cache/forward').glob('*.json'):
            r=json.loads(path.read_text());tr=pd.DataFrame(r['trajectories']);qid=r['id']
            assert list(tr.sample_index)==list(range(16)) and r['reference_tokens']==f.loc[qid,'reference_tokens']
            assert np.isclose(tr.length.mean(),f.loc[qid,'initial_length'])
            forward[qid]=[r['reference_nll'],tr.early.mean(),tr.overall.mean(),tr.ratio.mean()]
            stats.append(dict(device=r['device'],questions=1,trajectories=16,response_tokens=tr.length.sum(),
                              reference_tokens=r['reference_tokens'],scoring_hours=r['gpu_seconds']/3600,startup_hours=r['startup_seconds']/3600))
        assert set(forward)==set(f.index)
        f=f.join(pd.DataFrame.from_dict(forward,orient='index',columns=FORWARD));cols+=FORWARD
        c=pd.DataFrame(stats).groupby('device').sum();c.loc['total']=c.sum()
        c['gpu_hours']=c.scoring_hours+c.startup_hours;c.to_csv(OUT/'compute_costs.csv')
        f.to_csv(OUT/'question_level_features.csv')
    return f.reset_index().merge(pd.read_csv(OUT/'question_level_outcomes.csv'),on=['id','group'],validate='one_to_one'),cols
def cohorts(df):
    p=df[df.initial_count==0]
    return {'primary414':p,'primary_no_B2':p[p.group!='B2'],'all461':df,'all_no_B2':df[df.group!='B2']}
