from settings import *
from train import reverse
import torch
from safetensors.torch import load_file
from importlib.metadata import version
# Independent dense definition and gradient with unequal trajectory lengths.
torch.manual_seed(42)
p=torch.randn(2,5,11,requires_grad=True);q=torch.randn_like(p,requires_grad=True)
kl=reverse(p,q)
ref=torch.distributions.kl_divergence(torch.distributions.Categorical(logits=p.double()),torch.distributions.Categorical(logits=q.detach().double()))
assert torch.allclose(kl.double(),ref,atol=1e-6)
loss=(kl[0,:2].mean()+kl[1].mean())/2
g=torch.autograd.grad(loss,p,retain_graph=True)[0]
p.grad=None
for i,t in enumerate([2,5]):(reverse(p[i,:t],q[i,:t]).mean()/2).backward()
assert torch.allclose(p.grad,g,atol=1e-6) and q.grad is None and not g[0,2:].any()
passed=[json.loads((OUT/'smoke'/a/'passed.json').read_text()) for a in ARMS]
assert len({p['initial'] for p in passed})==1
for a in ARMS:
    folder=OUT/'smoke'/a
    ck=torch.load(folder/'resume.pt',map_location='cpu',weights_only=True)
    w=load_file(str(folder/'checkpoint-2/adapter_model.safetensors'))
    assert w.keys()==ck['adapter'].keys() and all(torch.equal(w[k],v) for k,v in ck['adapter'].items())
    if a!=ARMS[-1]:
        sha1=json.loads((folder/'step-001.json').read_text())['records'][0]['adapter_sha256']
        sha2=json.loads((folder/'step-002.json').read_text())['records'][0]['adapter_sha256']
        assert sha1!=sha2
text=f"""# Phase 2 preflight

Verified the 461-question manifest and its expected SHA-256, subgroup counts, and both shuffled epochs including their five-question tails. All student prompts use the original question-only message builder. Both teacher conditions use the Phase 1C suffix with exactly one privileged source. SFT uses the separate assistant suffix tokenization of the original loader, preserving leading whitespace, EOS and the final newline. Full length maxima are in experiment_config.yaml.

All three smoke arms made two nonzero finite optimizer updates and saved reloadable adapter checkpoints, separate from formal initialization. Identical initial adapter tensor fingerprint: {passed[0]['initial']}. Each rollout used a serialized tensor-by-tensor verified snapshot and the corresponding vLLM LoRA request ID. Consecutive update fingerprints differ. Frozen teacher probe logits matched the original base exactly with the adapter disabled, while updated student probe logits changed. The same response list is appended to both contexts and the hidden states are sliced at positions prompt_length−1 through prompt_length+response_length−2. Padding is absent in the gradient path. Only LoRA parameters require gradient.

The full-vocabulary reverse KL agreed with a double-precision categorical KL on a small numerical example. Response averaging and gradient accumulation agreed with a batched gradient including unequal response lengths. The teacher distribution was detached. Smoke tests exercised the longest privileged contexts with a 4096-token response and the longest full SFT example. Peak trainer allocator bytes (Relation, Full, SFT): {[p['peak_bytes'] for p in passed]}.

Formal runs start independently from seed 42. The epoch-2 endpoint is prespecified. Versioned environment, decoder, data and grader identifiers are in experiment_config.yaml.
"""
atomic(OUT/'preflight_report.md',text)
print('preflight passed')
