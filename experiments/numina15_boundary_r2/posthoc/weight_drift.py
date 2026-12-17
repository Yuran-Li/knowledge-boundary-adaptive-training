"""CPU-only relative Frobenius displacement of saved BF16 tensors from Initial."""
from collections import defaultdict
from contextlib import ExitStack
import csv
import json
from pathlib import Path
import torch
from safetensors import safe_open

OUT=Path(__file__).resolve().parent
EXP=OUT.parent

def main():
    torch.set_num_threads(4)
    paths={'Initial':Path(json.loads((EXP/'configs/protocol.json').read_text())['model'])}
    paths.update({f'{arm}_{step}':EXP/f'runs/{arm}_pilot/eval_step_{step}' for arm in ['sft','rlvr'] for step in [63,125]})
    sums=defaultdict(lambda: [0,0.,0.])
    with ExitStack() as stack:
        tensors={}
        for model,path in paths.items():
            weight_map=json.loads((path/'model.safetensors.index.json').read_text())['weight_map']
            files={f:stack.enter_context(safe_open(path/f,framework='pt',device='cpu')) for f in set(weight_map.values())}
            tensors[model]={k:files[f].get_slice(k) for k,f in weight_map.items()}
        for k,base in tensors['Initial'].items():
            part='embedding' if k=='model.embed_tokens.weight' else 'normalization' if 'norm' in k else 'attention' if 'self_attn' in k else 'MLP'
            for i in range(0,base.get_shape()[0],512):
                ref=base[i:i+512].float().reshape(-1)
                ref_sq=torch.dot(ref,ref).item()
                for model,table in tensors.items():
                    if model=='Initial':continue
                    value=table[k][i:i+512]
                    if part=='embedding' and 'lm_head.weight' in table:
                        assert torch.equal(value,table['lm_head.weight'][i:i+512])
                    diff=value.float().reshape(-1)-ref
                    diff_sq=torch.dot(diff,diff).item()
                    for group in ['all',part]:
                        s=sums[model,group]
                        s[0]+=ref.numel();s[1]+=ref_sq;s[2]+=diff_sq
        for model,t in tensors.items():assert set(t)-{'lm_head.weight'}==set(tensors['Initial'])
    with (OUT/'weight_drift.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(['checkpoint','group','parameters','relative_frobenius'])
        for (model,group),(n,ref,delta) in sorted(sums.items()):writer.writerow([model,group,n,(delta/ref)**.5])
if __name__=='__main__':main()
