from replay import *
import replay as rt
from types import SimpleNamespace
rt.enc=load(D/'cache/encoded.json');rt.bank=load(D/'cache/bank.json')
assert d.base.digest(C/'probe_manifest.json')==M['probe_hash']
assert cfg==load(D/'config.yaml')
assert tr.OUT==D
for s in M['specs']:
    a,j=s['arm'],s['batch']
    # Recover original routing state directly from the complete checkpoint, on CPU only.
    f=torch.load(s['checkpoint'],map_location='cpu',weights_only=False,mmap=True)
    assert f['config']==M['freeze']['config'] and len(f['rng'])==4 and len(f['optimizer']['state'])>0
    for b in s['chain']+[j]:
        m,w=work_for(a,b,f['state'])
        assert sum(v[0]=='SFT' for v in w)>0
        assert not ({o['id'] for o in probe['rows']} & {v[1] for v in w})
    print(s['key'],collections.Counter(v[0] for v in w))
    del f
print('CPU preflight passed')
