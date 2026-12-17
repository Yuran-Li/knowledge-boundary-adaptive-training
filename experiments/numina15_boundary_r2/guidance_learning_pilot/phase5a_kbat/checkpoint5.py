from data5 import *
import torch,numpy as np
from peft import get_peft_model_state_dict,set_peft_model_state_dict
def rng_state():return dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),numpy=np.random.get_state(),python=random.getstate())
def restore_rng(v):
    torch.set_rng_state(v['torch']);torch.cuda.set_rng_state(v['cuda']);np.random.set_state(v['numpy']);random.setstate(v['python'])
def save(path,m,opt,state,rng,order,manifest_hash,config_hash):
    tmp=path.with_suffix('.partial')
    torch.save(dict(adapter={k:v.detach().cpu() for k,v in get_peft_model_state_dict(m).items()},optimizer=opt.state_dict(),state=state,rng=rng,order=order,
                    manifest=manifest_hash,config=config_hash),tmp)
    tmp.replace(path)
def load(path,m,opt,order,manifest_hash,config_hash,rank):
    ck=torch.load(path,map_location='cpu',weights_only=False)
    assert ck['order']==order and ck['manifest']==manifest_hash and ck['config']==config_hash
    set_peft_model_state_dict(m,ck['adapter']);opt.load_state_dict(ck['optimizer']);restore_rng(ck['rng'][rank])
    assert all(torch.equal(v,get_peft_model_state_dict(m)[k].detach().cpu()) for k,v in ck['adapter'].items())
    return ck['state']
def link(source,dest):
    if dest.exists():assert os.path.samefile(source,dest)
    else:os.link(source,dest)
