from paths import *
import hashlib, random
from omegaconf import OmegaConf
from transformers import AutoTokenizer
from verl.utils.dataset.multiturn_sft_dataset import MultiTurnSFTDataset
import pyarrow.parquet as pq
def main():
    cfg=OmegaConf.load(E/'runs/sft_pilot/hydra/.hydra/config.yaml')
    t=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    ds=MultiTurnSFTDataset(str(E/'inputs/pilot_sft.parquet'),t,cfg.data)
    inp=pq.read_table(E/'inputs/pilot_sft.parquet').to_pylist()
    enc=js(D/'cache/encoded.json')
    manifest=list(lines(D/'pilot_training_manifest.jsonl'))
    src=P/'expanded_characterization/phase2_training_manifest.jsonl'
    p2={v['id']:v for v in lines(src)}
    import sys
    sys.path.insert(0,str(P2))
    import settings
    stats=[];dec=[];select=set(random.Random(42).sample(range(len(manifest)),10))
    eos=t.eos_token_id
    for n,(r,row) in enumerate(zip(manifest,inp,strict=True)):
        i=r['id'];assert row['id']==i
        data=ds[n];ids=data['input_ids'].tolist();att=data['attention_mask'].tolist();mask=data['loss_mask'].tolist()
        x,h,y=enc[i];first=mask.index(1);active=sum(att)
        gold=t.encode(r['solution']+t.eos_token+'\n',add_special_tokens=False)
        actual=[v for v,m in zip(ids,mask) if m]
        assert settings.encoded(t,dict(question=r['question'],reference_solution=r['solution']),'full_solution_opsd')==(x,h)
        if i in p2:assert settings.encoded(t,p2[i],'full_solution_sft')==(x,y)
        body=t.decode(y[:-2],skip_special_tokens=False,clean_up_tokenization_spaces=False)
        stats.append(dict(id=i,p2=i in p2,raw_body_preserved=body==r['solution'],prefix_exact=ids[:first]==x,
           full_exact=ids[:active]==x+y,target_exact=actual==gold==y,attention_exact=att==[1]*active+[0]*(len(ids)-active),
           loss_mask_exact=mask==[0]*len(x)+[1]*len(y)+[0]*(len(ids)-active),padding_count=len(ids)-active,
           missing_eos=not (actual[-2:]==[eos,t.encode('\n',add_special_tokens=False)[0]]),
           duplicate_eos=actual.count(eos)>1,unexpected_special=bool(set(gold[:-2])&set(t.all_special_ids)),
           raw_boxed='\\boxed' in r['solution'],seq_len=active,prompt_tokens=len(x),supervised_tokens=len(y)))
        if n in select:
            dec.append(dict(id=i,region=reg(r),rollout_eval_opsd_student_retention_prefix=t.decode(x),privileged_opsd_prefix=t.decode(h),
                 input_ids=ids[:active],padded_length=len(ids),first_label=first,first_predictor=first-1,
                 mask_runs=[[0,first],[1,active-first],[0,len(ids)-active]],supervised=t.decode(actual),raw_solution=r['solution']))
    put('serialization_checks.csv',stats)
    with (A/'loss_mask_examples.jsonl').open('w') as f:
        for r in dec:print(json.dumps(r,ensure_ascii=False),file=f)
if __name__=='__main__':main()
