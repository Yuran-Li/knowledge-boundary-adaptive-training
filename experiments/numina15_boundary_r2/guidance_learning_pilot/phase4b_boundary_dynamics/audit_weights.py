from common4b import *
from safetensors import safe_open
import torch
def check(path):
    keys=['model.layers.0.self_attn.q_proj.weight','model.layers.16.mlp.down_proj.weight','model.layers.35.self_attn.o_proj.weight']
    result={}
    files=sorted(path.glob('*.safetensors'));assert files
    for file in files:
        with safe_open(file,framework='pt',device='cpu') as f:
            avail=set(f.keys())
            for k in set(keys)&avail:
                v=f.get_tensor(k);assert torch.isfinite(v).all()
                result[k]=hashlib.sha256(v.to(torch.bfloat16).contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
    assert set(result)==set(keys)
    return result
if __name__=='__main__':
    present=[s for s in STEPS[1:] if (OUT/'training'/f'view_{s}'/'inference_provenance.json').exists()]
    output={'Initial':check(Path(MODEL))}
    for step in present:
        proof=check(OUT/'training'/f'view_{step}')
        assert all(proof!=r for r in output.values());output[str(step)]=proof
    dump(OUT/'training/weights_audit.json',output)
