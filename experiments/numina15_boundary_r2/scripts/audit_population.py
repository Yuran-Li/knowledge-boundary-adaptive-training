"""Describe the screening and fixed K8 allocation by source and domain."""
from collections import Counter
import csv
import json
from pathlib import Path
import statistics
from k8 import EXP,read


def summary():
    m=EXP/'manifests';res=EXP/'results'
    selected=read(m/'training.jsonl')
    elig={r['id']:r for p in sorted(m.glob('candidates-*.jsonl')) for r in read(p)}
    led=[r for p in sorted(m.glob('exclusions-*.jsonl')) for r in read(p)]
    counts={};selected_ids={r['id'] for r in selected};hist={}
    sizes={'eligible':[], 'selected':[], 'length_excluded':[]}
    for path in sorted((EXP/'runs/k8').glob('batch-*/grades-*.jsonl')):
        groups={}
        for r in read(path):groups.setdefault(r['id'],[]).append(r['score'])
        for q,scores in groups.items():
            assert len(scores)==8 and q not in hist
            hist[q]=None if None in scores else int(sum(scores))
    for r in led:
        rid=r['id'];eligible=rid in elig
        long=r['reason'] in ('over_sft_context','over_prompt_context')
        for field in ['source','domain']:
            group=counts.setdefault((field,r[field]),Counter())
            group['drawn']+=1;group['eligible']+=eligible;group['selected']+=rid in selected_ids
            group['length_excluded']+=long
            if rid in hist:
                k=hist[rid]
                if k is None:group['incomplete_k8']+=1
                else:group['measured']+=1;group['k'+str(k)]+=1
        if long:sizes['length_excluded'].append(r['target_tokens'])
        if eligible:sizes['eligible'].append(r['target_tokens'])
        if rid in selected_ids:sizes['selected'].append(r['target_tokens'])
    fields=['drawn','eligible','length_excluded','measured','incomplete_k8','selected',*('k'+str(i) for i in range(9))]
    with (res/'training_population.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(['dimension','value',*fields])
        for (field,value),c in sorted(counts.items()):writer.writerow([field,value,*[c[k] for k in fields]])
    output={}
    for key,values in sizes.items():
        v=sorted(values)
        points=(0,10,25,50,75,90,100)
        output[key]=dict(n=len(v),percentile={str(n):v[round((len(v)-1)*n/100)] if v else None for n in points})
    (res/'training_target_lengths.json').write_text(json.dumps(output,indent=2)+'\n')
    assert len(selected_ids)==2000 and len(led)==len({r['id'] for r in led})
    print('Audit population counts',len(led),len(elig),len(selected_ids))


if __name__=='__main__':summary()
