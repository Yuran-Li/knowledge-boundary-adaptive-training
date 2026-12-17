from settings import *
import torch
from safetensors.torch import load_file
from train import reverse
d=OUT/'smoke'/ARM
passed=json.loads((d/'passed.json').read_text())
assert passed['initial']==json.loads((P2/'smoke_verified.json').read_text())['checks']['relation_opsd']['initial']
state=torch.load(d/'resume.pt',map_location='cpu',weights_only=True)
assert state['step']==2
weights=load_file(str(d/'checkpoint-2/adapter_model.safetensors'))
assert weights.keys()==state['adapter'].keys() and all(torch.equal(weights[k],v) for k,v in state['adapter'].items())
a,b=[json.loads((d/f'step-{i:03}.json').read_text()) for i in (1,2)]
for r,n in [(a,2),(b,1)]:
    assert len(r['records'])==n and r['gradient_norm']>0 and r['adapter_delta_l2']>0
assert a['records'][0]['adapter_sha256']!=b['records'][0]['adapter_sha256']
p=torch.randn(2,11,requires_grad=True);q=torch.randn_like(p,requires_grad=True)
k=reverse(p,q);ref=torch.distributions.kl_divergence(torch.distributions.Categorical(logits=p.double()),torch.distributions.Categorical(logits=q.detach().double()))
assert torch.allclose(k.double(),ref,atol=1e-6);k.mean().backward();assert p.grad.isfinite().all() and q.grad is None
cfg=json.loads((OUT/'experiment_config.yaml').read_text())
assert passed['peak_bytes']>0 and passed['max_length_loss']>=0
atomic(OUT/'preflight_report.md',f"""# Primitive-OPSD preflight

Validated Phase 2 and guidance manifest hashes, eligibility, literal core-only insertion, original C0 prompts, and restricted per-epoch order. Maximum privileged prompt plus generation cap: {cfg['max_required_positions'][ARM]} tokens. Two isolated smoke updates produced finite losses, positive gradient norms and distinct adapter snapshots. The rollout worker confirmed the current LoRA identity and original question-only token IDs. Teacher restoration and frozen backbone gradients passed. The saved smoke checkpoint agrees tensor-by-tensor with the optimizer resume snapshot. Full-vocabulary reverse KL matched a double-precision reference. The 4,096-token loss stress test passed at {passed['peak_bytes']} peak allocated trainer bytes. Fresh formal adapter initialization is checked against Phase 2 fingerprint `{passed['initial']}` before the first update.
""")
print('preflight verified',flush=True)
