"""CPU-only reconstruction. No experiment imports, model loads, subprocesses or grading."""
import os, re, csv, json, datetime as dt
from pathlib import Path
from collections import defaultdict,Counter
from zoneinfo import ZoneInfo
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
O=Path(__file__).resolve().parent
A,C,D=[O.parent/x for x in ('phase5a_kbat','phase5b_no_sft','phase6a_guidance_credit')]
TZ=ZoneInfo('America/Toronto')
def get(f):return json.loads(f.read_bytes())
def stamp(f):return f.stat().st_mtime
def iso(t):return dt.datetime.fromtimestamp(t,TZ).isoformat(timespec='milliseconds')
def write(fn,rows):
    with (O/(fn+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        for r in rows:w.writerow({k:round(float(v),6) if isinstance(v,(float,np.floating)) else v for k,v in r.items()})
def stats(xs):
    if not len(xs):return dict(n=0)
    return dict(n=len(xs),total_s=sum(xs),mean_s=np.mean(xs),**dict(zip(('median_s','p90_s','p95_s','p99_s'),np.percentile(xs,[50,90,95,99]))))
def union(intervals):
    total=0;prev=0
    for a,b in sorted(intervals):
        total+=max(0,b-max(prev,a));prev=max(prev,b)
    return total
def split_length(rows):
    x,stop=np.array(rows).T
    return dict(rollouts=len(x),tokens=int(sum(x)),mean_tokens=x.mean(),**dict(zip(['p50','p90','p95','p99'],np.percentile(x,[50,90,95,99]))),length_stops=int(sum(stop)),length_pct=100*stop.mean(),at4096=int(sum(x==4096)))
def walltime(match):return dt.datetime.strptime('2026-'+match,'%Y-%m-%d %H:%M:%S').replace(tzinfo=TZ).timestamp()+.5
def corr(x,y):return np.corrcoef(x,y)[0,1] if np.std(x)>0 and np.std(y)>0 else None
def main():
    enc=get(A/'cache/encoded.json');bank=get(A/'cache/bank.json');order=get(A/'cache/order.json')
    hist={x['id']:('Zero' if x['k8_correct']==0 else 'Mixed' if x['k8_correct']<8 else 'All-correct') for x in map(json.loads,(A/'pilot_training_manifest.jsonl').read_text().splitlines())}
    batches=[];ranks=[];lengths=defaultdict(list);runs=[];cost={};intervals={};checks=[];engine=[]
    for arm,base in [('shared',A),('A',A),('B',A),('C',C)]:
        root=base/'formal'/arm
        files=sorted((root/'batches').glob('*/metrics.json'))
        logs=base/'logs'
        times=[]
        for k in range(4):
            text=(logs/f'formal-{arm}-gen-{k}.log').read_text()
            ts=[walltime(s) for s in re.findall(r'WARNING (.{14}) .*?No tokenizer found',text)]
            assert len(files)==len(ts) and ts==sorted(ts)
            times.append(ts)
            engine.append(dict(arm=arm,rank=k,markers=len(ts),ready=text.count('Core engine process 0 ready'),kv_tokens='|'.join(re.findall(r'GPU KV cache size: ([0-9,]+)',text)),warmup_seconds='|'.join(re.findall(r'warmup model\) took ([.0-9]+)',text)),graph_seconds='|'.join(re.findall('Graph capturing finished in ([0-9.]+)',text))))
        cp=sorted(logs.glob(f'cost-formal-{arm}-*.json'))
        rs=[]
        for f in cp:
            c=get(f);end=int(f.stem.split('-')[-1])/1e9
            assert c['devices']==list('01234567')
            rs.append((end-c['seconds'],end))
            runs.append(dict(arm=arm,start=iso(rs[-1][0]),end=iso(end),**c))
        # Entire process costs, including failures. Cut a two-round process at
        # the next inferred tick, charging the preceding save to the prior round.
        if arm=='shared':cost['R1']=sum(y-x for x,y in rs)
        else:
            nextfile=root/'batches/0501/metrics.json'
            boundary=stamp(nextfile)-get(nextfile)['seconds']
            cost[arm+'2']=sum(max(0,min(y,boundary)-x) for x,y in rs)
            cost[arm+'3']=sum(max(0,y-max(boundary,x)) for x,y in rs)
        prev=None
        for j,f in enumerate(files):
            m=get(f);b=m['batch'];rnd=m['round'];tag='R1' if rnd==1 else arm+str(rnd)
            assert b==m['optimizer_updates']==int(f.parent.name)
            ids=list(m['visits']);assert ids==order[rnd-1][8*((b-1)%250):8*((b-1)%250+1)]
            end=stamp(f);start=end-m['seconds'];marks=[t[j] for t in times]
            roll=[];grade=[];out=[None]*64;length=np.zeros((4,16),int)
            for k in range(4):
                rp=f.parent/f'roll-{k}.json';gp=f.parent/f'grades-{k}.json'
                roll.append(stamp(rp));grade.append(stamp(gp))
                raw=get(rp);g=get(gp)
                assert raw['ids']==ids and raw['sha']==m['sha'] and len(raw['responses'])==len(g)==16
                for a,z in enumerate(raw['responses']):
                    slot=4*a+k;i=ids[slot//8];v=m['visits'][i]
                    assert raw['seeds'][a]==1000000+(b-1)*64+slot and g[a]['score']==v['rewards'][slot%8]
                    n=len(z['token_ids']);stop=int(z['finish_reason']=='length')
                    assert 0<n<=4096
                    length[k,a]=n;out[slot]=n
                    for scope in (tag,'ALL'):
                        for key,label in [('history',hist[i]),('visit',v['state']),('action',v['action']),('overall','all')]:
                            lengths[scope,key,label].append((n,stop))
            assert sum(out)==m['generated_tokens']
            work=[]
            for a,(i,v) in enumerate(m['visits'].items()):
                act=v['action'];x,h,y=enc[i]
                if act in ('RLVR','OPSD'):
                    work.extend((act,n,len(x)+n,len(h if act=='OPSD' else x)+n) for n in out[8*a:8*a+8])
                if act=='SFT':work.append((act,len(y),len(x)+len(y),0))
            for i,pos in m['retention']:
                n=len(bank[i][pos]['tokens']);work.append(('RET',n,n+len(enc[i][0]),n+len(enc[i][0])))
            target=[sum(z[1] for z in work[k::4]) for k in range(4)]
            for key,values in m['components'].items():
                assert sum(z[1] for z in work if z[0]==key)==values[4] and sum(z[0]==key for z in work)==values[5]
            failure=arm=='C' and b==537
            gap=start-prev if prev else None
            if prev and not failure:
                assert 0<gap<12,(tag,b,gap)
                batches[-1]['post_gap_s']=gap
                batches[-1]['cycle_s']=gap+batches[-1]['tick_s']
            if not failure:
                assert start<min(marks)<=max(marks)<min(roll)<=max(roll)<=max(grade)<end
                assert all(r<=g for r,g in zip(roll,grade))
            if b%50==0:
                cpfile=root/f'periodic-{b}.pt'
                checks.append(dict(phase=tag,batch=b,checkpoint_bytes=cpfile.stat().st_size,metrics_to_checkpoint_mtime_s=stamp(cpfile)-end))
            counts=Counter(v['action'] for v in m['visits'].values())
            row=dict(phase=tag,batch=b,flag='recovery_only' if failure else 'cold' if j==0 else 'restart_warmup' if arm=='C' and b==538 else 'normal',metrics_time=iso(end),tick_s=m['seconds'],post_gap_s=None,cycle_s=None,
                     pre_marker_s=None if failure else max(marks)-start,rollout_window_s=max(roll)-max(marks),
                     reward_tail_s=None if failure else max(grade)-max(roll),update_window_s=None if failure else end-max(grade),
                     rollout_spread_s=max(roll)-min(roll),grade_spread_s=None if failure else max(grade)-min(grade),
                     gen_tokens=sum(out),train_tokens=sum(target),len_mean=np.mean(out),len_max=max(out),len_min=min(out),len_p90=np.percentile(out,90),cap_count=out.count(4096),
                     simulated_dp8_max_mean=float(np.mean(np.max(np.reshape(out,(8,8)),axis=0))),
                     simulated_dp8_capped_ranks=int(sum(np.max(np.reshape(out,(8,8)),axis=0)==4096)),
                     fraction_at_1024=np.mean(np.array(out)>=1024),fraction_at_2048=np.mean(np.array(out)>=2048),fraction_at_3072=np.mean(np.array(out)>=3072),
                     gen_max_over_mean=max(length.sum(1))/np.mean(length.sum(1)),train_max_over_mean=max(target)/np.mean(target),
                     peak_trainer_GiB=m['peak_trainer_bytes']/2**30,diagnostics=int((b-1)%25==0),
                     **{x+'_q':counts[x] for x in ['OPSD','SFT','RLVR','SKIP']},RET_draws=len(m['retention']),
                     **{x+'_tokens':int(m['components'][x][4]) for x in m['components']})
            batches.append(row);prev=end
            for k in range(4):
                wk=work[k::4]
                ranks.append(dict(phase=tag,batch=b,rank=k,train_gpu=k,gen_gpu=4+k,marker_midpoint=iso(marks[k]),roll_time=iso(roll[k]),grade_time=iso(grade[k]),gen_tokens=length[k].sum(),gen_max=length[k].max(),cap_count=sum(length[k]==4096),train_tokens=target[k],student_input=sum(z[2] for z in wk),teacher_input=sum(z[3] for z in wk),microbatches=len(wk),roll_rank_s=roll[k]-marks[k],verify_rank_s=None if failure and k==2 else grade[k]-roll[k],early_roll_s=max(roll)-roll[k],early_grade_s=None if failure else max(grade)-grade[k]))
        print(arm,len(files),flush=True)
    assert len(batches)==1750 and len(ranks)==7000
    assert len({(z['phase'],z['batch']) for z in batches})==1750
    write('batch_latency',batches);write('rank_workload',ranks);write('process_cost',runs);write('engine_audit',engine);write('checkpoint_samples',checks)
    write('length_summary',[dict(phase=p,dimension=k,label=l,**split_length(x)) for (p,k,l),x in lengths.items()])
    stages=[];summary=[];shards=[];eval_sum=[];rank_sum=[]
    missing='data_loading prompt_tokenization lora_sync_only teacher_forward student_forward full_vocab_KL RLVR_loss SFT_loss retention_KL backward optimizer_step routing distributed_communication barrier cpu_gpu_transfer checkpoint_only logging_only reward_parse_only reward_verify_only'.split()
    for phase,secs in [*cost.items(),('ALL',sum(cost.values()))]:
        bs=[b for b in batches if phase in ('ALL',b['phase'])]
        rr=[z for z in ranks if phase in ('ALL',z['phase'])]
        ok=[b for b in bs if b['flag']!='recovery_only']
        def arr(key,src=bs):return np.array([r[key] for r in src if r[key]!=None])
        def stage(name,x,status,share=False,note=''):
            stats1=stats(x)
            stages.append(dict(phase=phase,stage=name,evidence=status,**stats1,process_pct=100*sum(x)/secs if share else None,note=note))
        stage('process_wall',[secs],'measured' if phase in ('R1','ALL') else 'estimated',True,'cost receipts incl. failed attempts. Branch split at inferred start of batch 501')
        stage('tick_to_metrics',arr('tick_s'),'measured',True,'overlaps subwindows. C537 resumed tick only')
        stage('tick_to_next_tick',arr('cycle_s'),'estimated',False,'contiguous only, excludes terminal ticks and recovery gap')
        total=0
        for key in ['pre_marker_s','rollout_window_s','reward_tail_s','update_window_s','post_gap_s']:
            data=arr(key,ok)
            stage(key,data,'estimated',True,'exclusive process partition, excluding C537. Last gap on each process unavailable')
            total+=sum(data)
        assert secs>total
        stage('process_residual',[secs-total],'estimated',True,'launch, failures, C537, terminal saves and unassigned time')
        stage('verify_rank_s',arr('verify_rank_s',rr),'estimated',False,'parallel rank windows, not additive')
        stage('rank_rollout_window',arr('roll_rank_s',rr),'estimated',False,'per rank including C537 initial generation')
        stage('metrics_to_periodic_file',arr('metrics_to_checkpoint_mtime_s',[c for c in checks if phase in ('ALL',c['phase'])]),'estimated',False,'subset, overlaps post gap')
        for key in missing:stage(key,[],'unavailable')
        x=arr('rollout_window_s');g=arr('gen_tokens');t=arr('train_tokens')
        s=dict(phase=phase,batches=len(bs),process_h=secs/3600,gpu_h=secs/450,process_s_per_batch=secs/len(bs),sec_per_question=secs/len(bs)/8,sec_per_rollout=secs/len(bs)/64,gpu_s_per_question=secs/len(bs),gpu_s_per_rollout=secs/len(bs)/8,
               generated_tokens=sum(g),train_tokens=sum(t),gen_tokens_per_batch=g.mean(),train_tokens_per_batch=t.mean(),rollout_proxy_tok_s=sum(g)/sum(x),update_proxy_tok_s=sum(arr('train_tokens',ok))/sum(arr('update_window_s',ok)),e2e_gen_tok_s=sum(g)/secs,e2e_train_tok_s=sum(t)/secs,
               peak_trainer_GiB=max(arr('peak_trainer_GiB')),batch_max_4096_pct=100*np.mean(arr('len_max')==4096),r_mean_vs_tick=corr(arr('len_mean',ok),arr('tick_s',ok)),r_max_vs_tick=corr(arr('len_max',ok),arr('tick_s',ok)),r_mean_vs_roll=corr(g,x),r_max_vs_roll=corr(arr('len_max'),x),r_train_vs_update=corr(arr('train_tokens',ok),arr('update_window_s',ok)),mean_roll_skew=arr('gen_max_over_mean').mean(),mean_train_skew=arr('train_max_over_mean').mean(),mean_roll_spread_s=arr('rollout_spread_s').mean(),p95_roll_spread_s=np.percentile(arr('rollout_spread_s'),95),**{'tick_'+k:v for k,v in stats(arr('tick_s')).items()})
        for key in ['pre_marker_s','rollout_window_s','reward_tail_s','update_window_s','post_gap_s']:
            s[key+'_pct']=100*sum(arr(key,ok))/secs
        s['residual_pct']=100*(secs-total)/secs;summary.append(s)
        for k in range(4):
            rs=[r for r in rr if r['rank']==k]
            rank_sum.append(dict(phase=phase,rank=k,**{key:arr(key,rs).mean() for key in ['gen_tokens','train_tokens','gen_max','microbatches','student_input','teacher_input','roll_rank_s','verify_rank_s','early_roll_s','early_grade_s']},max4096_pct=100*np.mean(arr('gen_max',rs)==4096)))
        if phase=='ALL':continue
        base=C if phase.startswith('C') else A
        for f in sorted((base/'evaluation'/phase).glob('*/*.timing')):
            d=get(f);end=stamp(f);g=f.with_suffix('.grades');lock=f.with_suffix('.grades.lock')
            assert f.with_suffix('.jsonl').exists() and g.exists()
            shards.append(dict(phase=phase,domain=f.parent.name,shard=f.stem,**d,begin=end-d['seconds'],finish=end,grade_end=stamp(g),grade_delay_s=stamp(g)-end,lock_to_grade_s=stamp(g)-stamp(lock)))
        q=[z for z in shards if z['phase']==phase]
        assert sum(z['responses'] for z in q)==10800
        stage('evaluation_generation_shard',arr('seconds',q),'measured',False,'worker seconds including initialization and writes, not wall')
        stage('evaluation_grade_delay',arr('grade_delay_s',q),'estimated',False,'queue + restarts + grading; not CPU time')
        stage('evaluation_lock_to_grade',arr('lock_to_grade_s',q),'estimated',False,'first lock creation to grade mtime; may include retry and downtime')
        stage('evaluation_grading',[],'unavailable',False,'no clean service timer; see evaluation_shards.csv')
    for label,subset in [(k,[z for z in shards if z['phase']==k]) for k in cost]+[('5A',[z for z in shards if z['phase'][0]!='C']),('5B',[z for z in shards if z['phase'][0]=='C'])]:
        for dom in ['all','Zero','Mixed','All-correct','Omni']:
            q=[z for z in subset if dom in ('all',z['domain'])]
            a=min(z['begin'] for z in q);b=max(z['finish'] for z in q);e=max(z['grade_end'] for z in q)
            secs=sum(z['seconds'] for z in q)
            eval_sum.append(dict(phase=label,domain=dom,generation_union_s=union((z['begin'],z['finish']) for z in q),generation_span_s=b-a,through_last_grade_s=e-a,grading_tail_s=e-b,shard_gpu_h=secs/3600,responses=sum(z['responses'] for z in q),output_tokens=sum(z['tokens'] for z in q),worker_tok_s=sum(z['tokens'] for z in q)/secs,median_grade_delay_s=np.median([z['grade_delay_s'] for z in q]),median_lock_to_grade_s=np.median([z['lock_to_grade_s'] for z in q]),**stats([z['seconds'] for z in q])))
    for z in eval_sum:
        if z['domain']=='all':
            for key in ['generation_union_s','generation_span_s','through_last_grade_s','grading_tail_s']:
                stages.append(dict(phase=z['phase'],stage='evaluation_'+key,evidence='estimated',n=1,total_s=z[key],note='separate evaluation clock; do not add across checkpoints'))
    # Frozen snapshot of 6A. Never follow the shared fork symlink as new training.
    fail=get(D/'logs/cost-gpu-test-1797456901523472895.json')
    assert fail['returncode']==1
    stages.append(dict(phase='6A',stage='gpu_test_failed',evidence='measured',**stats([fail['seconds']]),note='availability assertion before training, single device'))
    for key in ['D2_training','D2_evaluation','guidance_credit',*missing]:
        stages.append(dict(phase='6A',stage=key,n=0,evidence='unavailable',note='no formal batch in snapshot'))
    for fn,z in [('round_summary',summary),('rank_summary',rank_sum),('pipeline_breakdown',stages),('evaluation_shards',shards),('evaluation_summary',eval_sum)]:write(fn,z)
if __name__=='__main__':main()
