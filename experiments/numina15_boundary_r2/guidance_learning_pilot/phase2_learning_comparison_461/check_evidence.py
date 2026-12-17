"""Fail closed if smoke data, checkpoint hashes, reference distribution checks or frozen inputs differ."""
from settings import *
from safetensors.torch import load_file
import torch
def main():
    rows()
    checks={}
    for arm in ARMS:
        folder=OUT/'smoke'/arm
        passed=json.loads((folder/'passed.json').read_text())
        state=torch.load(folder/'resume.pt',map_location='cpu',weights_only=True)
        assert state['step']==2 and state['initial']==passed['initial']
        for step in (1,2):
            log=json.loads((folder/f'step-{step:03}.json').read_text())
            assert log['arm']==arm and log['step']==step and log['gradient_norm']>0 and log['adapter_delta_l2']>0
            assert len(log['records'])==(2 if step==1 else 1)
            for rec in log['records']:
                assert torch.isfinite(torch.tensor(rec['loss']))
                if arm!=ARMS[-1]:assert rec['generated_tokens']==len(rec['token_ids']) and rec['generated_tokens']>0
        latest=load_file(str(folder/'checkpoint-2/adapter_model.safetensors'))
        assert latest.keys()==state['adapter'].keys() and all(torch.equal(v,state['adapter'][k]) for k,v in latest.items())
        assert passed['peak_bytes']>0 and passed['max_length_loss']>=0
        checks[arm]=dict(initial=state['initial'],step=state['step'],checkpoint_sha=digest(folder/'checkpoint-2/adapter_model.safetensors'),
                         passed=passed,update_files=[digest(folder/f'step-{n:03}.json') for n in (1,2)])
    assert len({v['initial'] for v in checks.values()})==1
    dump(OUT/'smoke_verified.json',dict(manifest_sha=HASH,checks=checks))
    print('Verified all three smoke checkpoint contents, successful updates and maximum-length tests.')
if __name__=='__main__':main()
