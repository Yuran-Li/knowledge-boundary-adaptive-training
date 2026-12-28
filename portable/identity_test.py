"""Run the real plan builder, handoff reader and eval selection with no model construction."""
import sys,os,json,dataclasses,shutil
from pathlib import Path
sys.path[:0]=[str(Path.cwd()),str(Path(__file__).resolve().parent)]
from foundation import Q,COMMIT,source,load,dump,sha,uid,require,PINS,METHODS
from src.kbat.baseline.core import plan,integrity,private,snapshot,cfg
from src.kbat.baseline.state import schedule
from src.kbat.common import ROOT,commit
from src.kbat.handoff import check_adapter,CONFIG,WEIGHT
from job import select_eval

def main():
    work=Path(sys.argv[1])
    expected=load(PINS/'plans.json')
    assert not os.getenv('CUDA_VISIBLE_DEVICES') and commit()==COMMIT
    assert integrity()==load(PINS/'reference.json')['implementation']
    snap=snapshot(Q,True)
    base=cfg(Q)['base']
    assert snap.parts[-3:]==('models--Qwen--Qwen3-4B-Instruct-2507','snapshots',base['revision'])
    plans={}
    for m in METHODS:
        sealed=plan(Q,m)
        key=Q+'-'+m
        assert uid({k:v for k,v in sealed.items() if k!='directory'})==expected[key]
        exp=plan(Q,m,'portable-cpu-check')
        assert exp['config']==sealed['config'] and exp['steps']==exp['max_updates']==64
        assert exp['presentations']==1024 and exp['online']==8192 and exp['responses_per_batch']==128
        assert (exp['config']['train_devices'],exp['config']['sample_devices'])==(4,4)
        plans[m]=dict(config=exp['config_sha'],order=exp['order_sha'],semantic=expected[key],
                      schedule=[schedule(exp['config'],n) for n in [0,1,2,64]])
    # Only the test fixture's base path is different. No weight tensor is rewritten.
    old=private()/'data/kbat1024/v1'/Q/'m1'
    temp=work/'adapter-fixture';temp.mkdir()
    c=load(old/CONFIG)
    (temp/WEIGHT).symlink_to(old/WEIGHT)
    c['base_model_name_or_path']=str(snap)
    dump(temp/CONFIG,c)
    check_adapter(temp,base=base,fixed=True)
    c['base_model_name_or_path']=str(private()/'models/qwen'/base['revision'])
    dump(temp/CONFIG,c)
    try:check_adapter(temp,base=base,fixed=True)
    except ValueError as e:assert 'adapter/base incompatible' in str(e)
    else:raise AssertionError('incompatible path unexpectedly passed')
    (temp/WEIGHT).unlink()
    b,u,j,x,target,rule=select_eval()
    assert b=='MATH500' and j==0 and x['cap']==8192
    assert not any(k in sys.modules for k in ('vllm','torch','src.kbat.baseline.runtime'))
    dump(work/'identity.json',dict(commit=commit(),plans=plans,implementation=integrity(),adapter_layout='CPU_PASS',
        eval_probe=dict(bench=b,id=u,draw=j,seed=x['seed'],rule=rule,request=uid(x)),data_root=str(private())))
if __name__=='__main__':main()
