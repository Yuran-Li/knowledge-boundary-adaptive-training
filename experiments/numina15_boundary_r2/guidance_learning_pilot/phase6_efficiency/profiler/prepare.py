"""Prepare an isolated Phase 5 A/B/C copy. This entry point never starts training."""
from pathlib import Path
import shutil,hashlib,ast,sys,re
HERE=Path(__file__).resolve().parent
P=HERE.parents[1]
EXPECTED={'trainer5.py':'47549f293e0a07cc5e9a86d01ee5fcf55fa002b3124e4cf95a481deb3f6b1dd5',
          'generate5.py':'96eddead80ff05dd66b505b6631bd3280f2889d7161219f9ccd052dfa1367318',
          'objectives.py':'dd90492abcd6f7722e27594edaa55393eda4f892b017b9e42d23debd7420452e'}
# Inclusive source lines, indentation, stage, CUDA event flag.
TR=[(39,39,4,'model_setup',False),(42,42,4,'data_loading',False),(51,51,8,'checkpoint_load',False),
    (76,76,12,'lora_and_broadcast',False),(77,78,12,'prompt_lookup',False),(83,83,16,'rollout_rpc',False),
    (84,84,16,'roll_write',False),(88,96,16,'verification_and_write',False),
    (97,97,12,'rollout_gather',False),(98,104,12,'route_and_build',False),(105,105,12,'zero_grad',True),
    (115,116,16,'metrics_reduce',True),(117,119,16,'diagnostic_grad',True),
    (123,123,12,'commit',False),(124,124,12,'state_gathers',False),(126,128,16,'logging',False),
    (129,132,16,'checkpoint',False),(134,134,12,'barrier',False)]
OB=[(27,27,8,'teacher',True),(28,28,4,'student_and_targets',True),
    (31,33,8,'head_projection',True),(34,40,8,'loss',True),(41,41,8,'head_backward',True),(42,42,4,'backbone_backward',True)]
GE=[(47,48,8,'hash_and_request',False),(49,49,8,'vllm_generate',False),(50,54,8,'unpack_and_write',False)]
def instrument(file,text,enabled=True):
    if not enabled:return text
    if hashlib.sha256(text.encode()).hexdigest()!=EXPECTED[file]:raise ValueError('source drift: '+file)
    lines=text.splitlines()
    ranges={'trainer5.py':TR,'objectives.py':OB,'generate5.py':GE}[file]
    def snippet(j):
        if file=='trainer5.py':
            if j==122:
                return """                with _prof.span('gradient_reduce',True):sum_grads([p.grad for p in params])
                with _prof.span('clip',True):norm=float(clip_grad_norm_(params,cfg['clip'],error_if_nonfinite=True))
                with _prof.span('optimizer',True):opt.step()"""
            if j==37:return "    os.environ['EFF_GEN_RANK']=str(rank)\n    _prof.begin(0,rank)\n"+lines[j-1]
            if j==70:return lines[j-1]+"\n    _prof.finish()\n    _prof.cuda=torch.cuda"
            if j==73:return '            _prof.begin(b+1,rank)\n'+lines[j-1]
            if j==135:return """            _prof.finish(generated_tokens=sum(len(o['token_ids']) for o in outputs),train_tokens=sum(len(t[4]) for t in mine),microbatches=len(mine))
    finally:
        try:_prof.flush(wait=True)
        finally:gen.close();dist.destroy_process_group()"""
        if file=='generate5.py':
            if j==41:return """    _rank=int(os.environ['EFF_GEN_RANK'])
    _prof.begin(0,_rank,'generator')
    with _prof.span('engine_start'):
    """+lines[j-1]+"\n    _prof.finish()"
            if j==46:return lines[j-1]+"\n        _prof.begin(version,_rank,'generator')"
        return lines[j-1]
    output=['from probe import rec as _prof']
    for j,line in enumerate(lines,1):
        region=next((p for p in ranges if p[0]<=j<=p[1]),None)
        if not region:output.append(snippet(j));continue
        first,last,indent,label,gpu=region
        if j==first:
            key=repr(label)+("+'.'+kind" if file=='objectives.py' else '')
            output.append(' '*indent+f'with _prof.span({key},{gpu}):')
        output.append('    '+snippet(j))
        if file=='generate5.py' and j==54:
            output.append("        _prof.finish(generated_tokens=sum(len(z['token_ids']) for z in records))")
    result='\n'.join(output)+'\n'
    compile(result,file,'exec')
    return result

def prepare(name,arm,enabled):
    if not re.fullmatch(r'[a-zA-Z0-9_-]+',name) or arm not in ('A','B','C'):raise ValueError('invalid run or arm')
    root=HERE.parent/'bench'
    if root.is_symlink():raise ValueError('unsafe destination')
    dest=root/name
    dest.mkdir(parents=True,exist_ok=False)
    base=P/('phase5b_no_sft' if arm=='C' else 'phase5a_kbat')
    (dest/'logs').mkdir();(dest/'formal'/'shared').mkdir(parents=True)
    for n in ['config.yaml','freeze.json','pilot_training_manifest.jsonl']:
        shutil.copyfile(base/n,dest/n)
    # Only source inputs are linked. All writes land in a fresh, private branch.
    (dest/'cache').symlink_to((base/'cache').resolve(),target_is_directory=True)
    (dest/'formal/shared/round1.pt').symlink_to((base/'formal/shared/round1.pt').resolve())
    for n in [*EXPECTED,'data5.py','checkpoint5.py','routing.py','run5.py']:
        text=(base/n).read_text()
        if n=='data5.py':text=text.replace('P=OUT.parent',f'P=Path({str(P)!r})')
        if n in EXPECTED:text=instrument(n,text,enabled)
        if n=='run5.py': # generator requires only its original availability check
            text=text.split('def devices(')[0]
        compile(text,n,'exec')
        (dest/n).write_text(text)
    shutil.copyfile(HERE/'probe.py',dest/'probe.py')
    (dest/'arm').write_text(arm)
    (dest/'mode').write_text('on' if enabled else 'off')
    print(dest)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('--arm',choices=['A','B','C'],default='C')
    p.add_argument('--instrument',action='store_true')
    a=p.parse_args();prepare(a.name,a.arm,a.instrument)
