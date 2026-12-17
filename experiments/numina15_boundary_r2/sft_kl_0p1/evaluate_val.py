"""Checkpoint selection and paired K32 via the archived model prompt, sampler and reference-v3 grader."""
import os as _kbat_os
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from worker_costs import finish

EXP=Path(__file__).resolve().parents[1]
ROOT=EXP.parents[1]
sys.path.insert(0,str(ROOT))
from src.datasets.math import math_messages
from src.generation import StudentGenerator
from src.recovery_matrix.math_regrade import load_regrade_golds, regrade_batches

def read(p):
    return [json.loads(line) for line in p.read_text().splitlines()]
def sha(v):return hashlib.sha256(v.encode()).hexdigest()
def atomic(p,records):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records));tmp.replace(p)
def arguments():
    p=argparse.ArgumentParser()
    p.add_argument('cohort',choices=['selection','val32'])
    p.add_argument('name');p.add_argument('checkpoint',type=Path)
    p.add_argument('--gpus',default=os.environ.get('NUMINA_EVAL_GPUS','0,1,2,3,4,5,6,7'));p.add_argument('--worker',type=int)
    return p.parse_args()
def main(a):
    devices=a.gpus.split(',');meta=json.loads((ROOT/'results/section1_omni_math_test_confirmation_v1/k32_v1/runtime_config.json').read_text())
    roster=read(ROOT/'results/section1_multistudent_800_v1/roster.jsonl')
    source=Path(_kbat_os.environ['HF_HOME'] + '/hub/datasets--KbsdJames--Omni-MATH/snapshots')/meta['dataset_revision']/'test.jsonl'
    question=[r['problem'] for r in read(source)]
    with (ROOT/'results/section1_qwen_split_integration_v1/k32_questions.csv').open() as f:
        strata={r['problem_id']:r['stratum'] for r in csv.DictReader(f)}
    elig={'selection':lambda r:r['split']=='Val','initial_dev':lambda r:r['split']!='Test',
        'fresh_zero':lambda r:strata[r['problem_id']]=='zero','val32':lambda r:r['split']=='Val'}[a.cohort]
    k=4 if a.cohort=='selection' else 32
    seed={'selection':142,'initial_dev':42,'val32':42,'fresh_zero':3042}[a.cohort]
    selected=[r for r in roster if elig(r)]
    tasks=[(r,j) for r in sorted(selected,key=lambda r:r['problem_id']) for j in range(k)]
    assert len(tasks)=={'selection':400,'initial_dev':16000,'fresh_zero':8352,'val32':3200}[a.cohort]
    assert all(r['split']=='Val' for r in selected)
    out=EXP/'sft_kl_0p1'/'evaluation'/a.name/a.cohort;out.mkdir(parents=True,exist_ok=True)
    ckpt=a.checkpoint.resolve()
    assert ckpt.is_dir() and list(ckpt.glob('*.safetensors'))
    # Compute this once in the supervisor. Tie resumable samples to weight bytes.
    fingerprint_path=out/'weights_sha256.json'
    if a.worker is None:
        weights={}
        for shard in sorted(ckpt.glob('*.safetensors')):
            with shard.open('rb') as stream:
                weights[shard.name]=hashlib.file_digest(stream,'sha256').hexdigest()
        if fingerprint_path.exists():assert json.loads(fingerprint_path.read_text())==weights
        else:
            tmp=fingerprint_path.with_suffix(f'.{os.getpid()}.tmp')
            tmp.write_text(json.dumps(weights,sort_keys=True,indent=2)+'\n');tmp.replace(fingerprint_path)
    else:
        weights=json.loads(fingerprint_path.read_text())
    setup=dict(weight_sha256=weights,cohort=a.cohort,name=a.name,model_path=str(ckpt),base=str(meta['model']['path']),start_seed=seed,k=k,
        task_count=len(tasks),batch_size=16,ids_sha256=sha(json.dumps([r['problem_id'] for r in selected])),
        config_sha256=hashlib.sha256((ckpt/'config.json').read_bytes()).hexdigest(),sampling=meta['sampling'],grader=meta['grader'])
    protocol=sha(json.dumps(setup,sort_keys=True))
    if a.worker is None:
        with (out/'launch.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            spec=out/'config.json'
            if spec.exists():assert json.loads(spec.read_text())==setup
            else:spec.write_text(json.dumps(setup,indent=2)+'\n')
            marker=out/'complete.json'
            if marker.exists():
                assert json.loads(marker.read_text())['protocol']==protocol
                print(f'Verifying saved {a.cohort} batches for {a.name}',flush=True)
            else:
                procs=[];started=[]
                for rank,device in enumerate(devices):
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,HF_HOME=_kbat_os.environ['HF_HOME'],HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
                    log=out/f'gpu{device}-{int(time.time())}.log'
                    started.append(time.monotonic())
                    with log.open('w') as f:
                        proc=subprocess.Popen([sys.executable,'-u',__file__,*sys.argv[1:],'--worker',str(rank)],env=env,stdout=f,stderr=subprocess.STDOUT)
                    print(json.dumps(dict(device=device,pid=proc.pid,log=str(log))),flush=True);procs.append(proc)
                codes=finish(out,procs,started,devices)
                if any(codes):raise RuntimeError(codes)
            outputs=[]
            for i in range(0,len(tasks),16):
                for r,(q,j) in zip(read(out/f'{i:05}.jsonl'),tasks[i:i+16],strict=True):
                    assert r['protocol']==protocol and (r['problem_id'],r['sample_index'],r['seed'])==(q['problem_id'],j,seed+j)
                    outputs.append({k:v for k,v in r.items() if k not in {'raw_generation','token_ids'}})
            atomic(out/'grades.jsonl',outputs)
            if a.cohort=='selection':
                diag=[r for r in outputs if strata[r['problem_id']]!='unknown']
                assert len(diag)==88*4 and all(isinstance(r['is_correct'],bool) for r in diag)
                score=sum(r['is_correct'] for r in diag)/len(diag)
            else:score=None
            (out/'complete.json').write_text(json.dumps(dict(protocol=protocol,count=len(outputs),questions=len(selected),unknown=sum(r['is_correct'] is None for r in outputs),
                selection_score=score,selection_scorable_n=88 if a.cohort=='selection' else None),indent=2))
        return
    model={**meta['model'],'path':str(ckpt)}
    if a.cohort in {'initial_dev','fresh_zero'}:assert ckpt==Path(meta['model']['path'])
    gen=StudentGenerator(model,meta['sampling'])
    # HF export must carry the original tokenizer and template, independent of parameter updates.
    from transformers import AutoTokenizer
    before=AutoTokenizer.from_pretrained(meta['model']['path'],local_files_only=True)
    assert gen.load_tokenizer().chat_template==before.chat_template and gen.tokenizer.get_vocab()==before.get_vocab()
    golds=load_regrade_golds()
    for i in range(16*a.worker,len(tasks),16*len(devices)):
        path=out/f'{i:05}.jsonl';chunk=tasks[i:i+16]
        if path.exists():
            for r,(q,j) in zip(read(path),chunk,strict=True):assert r['protocol']==protocol and r['problem_id']==q['problem_id'] and r['sample_index']==j
            continue
        prompts=[gen.render(math_messages(question[q['source_index']])) for q,j in chunk]
        assert all(gen.count_tokens(p)+4096+8<=model['max_model_len'] for p in set(prompts))
        t0=time.time();outputs=gen.generate(prompts,[seed+j for _,j in chunk],[4096]*len(chunk))
        records=[]
        for (q,j),p,g in zip(chunk,prompts,outputs,strict=True):
            records.append(dict(protocol=protocol,split=q['split'],problem_id=q['problem_id'],sample_index=j,seed=seed+j,prompt_sha256=sha(p),
               raw_generation=g['text'],output_sha256=sha(g['text']),output_tokens=g['output_tokens'],prompt_tokens=g['prompt_tokens'],finish_reason=g['finish_reason'],
               batch_wall_seconds=g['batch_wall_seconds']))
        _,grades=next(regrade_batches([records],golds,meta['grader_config']))
        for row,grade in zip(records,grades,strict=True):row.update(grade)
        atomic(path,records)
        print(f'finished batch offset {i} in {time.time()-t0:.1f}s',flush=True)
    gen.close()
if __name__=='__main__':main(arguments())
