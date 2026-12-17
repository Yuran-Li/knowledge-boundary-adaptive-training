"""Detect exact lexical repetition, without scoring or inferring reasoning from output length."""
import json
from pathlib import Path
import pandas as pd
from deep_analysis import OUT,EXP,TEST,MODELS,rows,save

def main():
    test_ids={r['problem_id'] for r in rows(TEST/'inputs.jsonl')}
    samples=[]
    for m in MODELS:
        folder=TEST/'raw' if m=='Initial' else EXP/'evaluation'/m/'k32'
        for f in sorted(folder.glob('[0-9]*.jsonl')):
            for r in rows(f):
                if r['problem_id'] not in test_ids:continue
                text=r['raw_generation'][-1024:]
                if len(text)<1024:continue
                grams=[text[i:i+32] for i in range(len(text)-31)]
                samples.append((m,r['problem_id'],r['sample_index'],r['finish_reason'],1-len(set(grams))/len(grams),text[-160:]))
    df=pd.DataFrame(samples,columns=['model','id','j','finish','repeated','ending'])
    tab=[];examples=[]
    for (m,finish),g in df.groupby(['model','finish']):
        tab.append(dict(model=m,finish=finish,n=len(g),gt50=int((g.repeated>.5).sum()),gt80=int((g.repeated>.8).sum()),median=g.repeated.median()))
        flag=g[g.repeated>.8]
        if len(flag):
            examples.extend(flag.sort_values(['id','j']).iloc[[len(flag)//2]].to_dict('records'))
    save(pd.DataFrame(tab),'repetition');save(pd.DataFrame(examples),'repetition_examples')
if __name__=='__main__':main()
