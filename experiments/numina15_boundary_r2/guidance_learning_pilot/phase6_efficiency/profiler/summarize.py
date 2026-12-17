"""CPU-only per-stage aggregation and plots. Never sum ranks as wall time."""
import csv, json, os, sys, tempfile
from pathlib import Path
from collections import defaultdict
def summarize(d):
    d=Path(d)
    tables=[];seen=set();stages=[]
    for f in sorted(d.glob('*.jsonl')):
        with f.open() as stream:
            for line in stream:
                x=json.loads(line)
                key=x['role'],x['rank'],x['batch']
                if key in seen:raise ValueError(f'duplicate batch {key}')
                seen.add(key)
                spans=x.pop('spans')
                x['wall_ms']=(x['stop_ns']-x['start_ns'])/1e6;tables.append(x)
                groups=defaultdict(list)
                for s in spans:groups[s['stage']].append(s)
                for k,v in groups.items():
                    events=[s['cuda_stream_ms'] for s in v if s['cuda_stream_ms'] is not None]
                    stages.append(dict(role=key[0],rank=key[1],batch=key[2],stage=k,count=len(v),wall_ms=sum(s['wall_ms'] for s in v),cuda_stream_ms=sum(events) if events else None))
    if not tables:raise ValueError('no trace records')
    for name,rows in [('batches',tables),('stages',stages)]:
        with (d/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
    with tempfile.TemporaryDirectory(dir=d) as cache:
        os.environ.update(MPLCONFIGDIR=cache,MPLBACKEND='Agg',CUDA_VISIBLE_DEVICES='')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(1,2,figsize=(12,5),layout='constrained')
        for role,rank in sorted({(x['role'],x['rank']) for x in tables}):
            rows=sorted([(x['batch'],x['wall_ms']/1000) for x in tables if x['role']==role and x['rank']==rank and x['batch']])
            if rows:ax[0].plot(*zip(*rows),'.-',label=f'{role} {rank}')
        ax[0].set(xlabel='Batch',ylabel='Wall seconds',title='Per-rank envelopes (overlap across roles)')
        if ax[0].lines:ax[0].legend(fontsize=8,ncol=2)
        sums=defaultdict(float)
        for x in stages:
            if x['batch'] and x['cuda_stream_ms'] is not None:sums[x['stage']]+=x['cuda_stream_ms']/1000
        top=sorted(sums,key=sums.get)[-12:]
        ax[1].barh(top,[sums[k] for k in top],color='#136b70')
        ax[1].set(xlabel='Summed trainer stream seconds',title='CUDA intervals, not wall time')
        for ext in ['png','pdf']:fig.savefig(d/('profile.'+ext),dpi=160)
        plt.close(fig)
    return tables,stages
if __name__=='__main__':summarize(sys.argv[1])
