"""D2: mask and credit from exact sampled IDs. No change to C policy denominators or KL."""
from protocol import *
import ast,re,math,functools,time,torch
from src.graders.math_grade import _WORKER
node=next(f for f in ast.parse(_WORKER).body if isinstance(f,ast.FunctionDef) and f.name=='_last_boxed')
ns={};exec(compile(ast.Module(body=[node],type_ignores=[]),'archived_boxed','exec'),ns)
@functools.lru_cache(None)
def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
@functools.lru_cache(None)
def special():
    t=tokenizer();g=load(Path(MODEL)/'generation_config.json')
    return set(t.all_special_ids)|{k for k,v in t.added_tokens_decoder.items() if v.special}|set(g['eos_token_id'])|{g['pad_token_id']}
def boundary(y):
    t=tokenizer()
    def decode(v):return t.decode(v,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    text=decode(y);boxes=list(re.finditer(r'\\boxed\s*\{',text))
    if not boxes:return None
    hit=boxes[-1];k=hit.start()
    if k and text[k-1]=='\\':return None
    span,flag=ns['_last_boxed'](text)
    if flag!='boxed' or not span:return None
    dep=1;escaped=False
    for pos in range(hit.end(),len(text)):
        ch=text[pos]
        if escaped:escaped=False;continue
        if ch=='\\':escaped=True;continue
        if ch=='{':dep+=1
        elif ch=='}':dep-=1
        if dep==0:
            if text[hit.end():pos].strip()!=span:return None
            break
    if dep:return None
    # Locate the token that contains the first backslash. A straddling token stays unweighted.
    lo=0;hi=len(y)
    while hi-lo>1:
        mid=(lo+hi)//2
        if len(decode(y[:mid]))<=k:lo=mid
        else:hi=mid
    before=decode(y[:lo]);after=decode(y[:hi])
    if not (text.startswith(before) and len(before)<=k<len(after) and after[:k+1]==text[:k+1]):return None
    return lo
def eligible(y):
    cut=boundary(y)
    return [cut is not None and j<cut and v not in special() for j,v in enumerate(y)],cut
def trigger(prev,group,correct):
    return prev['action']=='OPSD' and prev['correct']==0 and 1<=group<=7 and bool(correct)
def phase6_weights(previous_opsd,previous_correct,group_correct,correct,logp_hint,logp_plain,policy_mask,eligible):
    n=len(policy_mask);assert len(eligible)==n
    weights=[1.0]*n
    if not (previous_opsd and previous_correct==0 and 1<=group_correct<=7 and correct):return weights
    ix=[t for t in range(n) if policy_mask[t] and eligible[t]]
    if len(ix)<=1:return weights
    assert len(logp_hint)==len(logp_plain)==n
    for t in ix:
        d=float(logp_hint[t])-float(logp_plain[t])
        if not math.isfinite(d):raise ValueError('nonfinite paired log probability')
        weights[t]=1.+min(1.,max(0.,d))
    mean=math.fsum(weights[t] for t in ix)/len(ix)
    for t in ix:weights[t]/=mean
    return weights
@torch.no_grad()
def normalize(h,p,mask):
    assert h.shape==p.shape==mask.shape and h.ndim==1 and mask.dtype==torch.bool
    w=torch.ones_like(h,dtype=torch.float32)
    if int(mask.sum())<2:return w
    diff=h[mask].double()-p[mask].double()
    if not torch.isfinite(diff).all():raise ValueError('nonfinite paired log probability')
    u=1.+diff.clamp(0.,1.);w[mask]=(u/u.mean()).float()
    return w
@torch.no_grad()
def paired(m,x,h,y,plain_hidden):
    from objectives import hidden
    head=m.get_output_embeddings();token=torch.tensor(y,device=plain_hidden.device)
    def score(z):
        assert z.shape[0]==len(y) and not z.requires_grad
        return torch.cat([head(z[j:j+128]).float().log_softmax(-1).gather(1,token[j:j+128,None]).flatten() for j in range(0,len(y),128)])
    with m.disable_adapter():
        p=score(plain_hidden)
        hint_hidden=hidden(m,h,y)
        scores=score(hint_hidden)
    assert p.dtype==scores.dtype==torch.float32 and not scores.requires_grad and not p.requires_grad
    return scores,p
@torch.no_grad()
def credit(m,x,h,y,plain_hidden,record):
    cuda=plain_hidden.is_cuda
    if cuda:torch.cuda.synchronize()
    t=time.monotonic()
    mask,cut=eligible(y);e=torch.tensor(mask,dtype=torch.bool,device=plain_hidden.device)
    w=torch.ones(len(y),device=e.device);forwards=0;reason='';pos=0
    if max(len(h),len(x))+len(y)>m.get_base_model().config.max_position_embeddings:reason='context_limit'
    else:
        a,b=paired(m,x,h,y,plain_hidden);forwards=1
        w=normalize(a,b,e);pos=int(((a>b)&e).sum())
        if cut is None:reason='no_reliable_box'
        elif sum(mask)<2:reason='short_mask'
        elif not pos:reason='no_positive'
        elif not (w!=1).any():reason='constant'
        record.update(h_logp=a.cpu().tolist(),p_logp=b.cpu().tolist())
    assert not w.requires_grad and torch.isfinite(w).all() and w.min()>=.5 and w.max()<=2
    assert (w[~e]==1).all() and (not e.any() or abs(w[e].double().mean().item()-1)<1e-6)
    if cuda:torch.cuda.synchronize()
    record.update(tokens=len(y),cut=cut,eligible=sum(mask),positive=pos,changed=bool((w!=1).any()),reason=reason,
        minimum=float(w.min()),maximum=float(w.max()),weights=w.cpu().tolist(),extra_forward=forwards,
        extra_teacher_input_tokens=forwards*(len(h)+len(y)),reused_plain_hidden=bool(forwards),seconds=time.monotonic()-t,
        peak_allocated_bytes=torch.cuda.max_memory_allocated() if cuda else 0)
    return w
