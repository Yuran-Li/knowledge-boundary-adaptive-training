"""Read only the retained adapter pair for each arm's final optimizer step, in bounded blocks."""
from paths import *
import hashlib,struct,time,numpy as np
def header(f):
    n=f.read(8);h=f.read(struct.unpack('<Q',n)[0]);m=json.loads(h);m.pop('__metadata__',None)
    return n+h,m
def main():
    out=[];nll={}
    for arm,step,rnd in [('shared',250,1),('A',750,3),('B',750,3)]:
        root=D/'formal'/arm;m=js(root/'batches'/f'{step:04d}'/'metrics.json')
        with (root/'rollout_adapter/adapter_model.safetensors').open('rb') as p,(root/f'round{rnd}_adapter/adapter_model.safetensors').open('rb') as q:
            hp,s=header(p);hq,t=header(q);assert s==t and all(v['dtype']=='F32' for v in s.values())
            sha=hashlib.sha256(hp);sq=0.
            while True:
                a=p.read(2**20);b=q.read(2**20);assert len(a)==len(b)
                if not a:break
                sha.update(a);delta=np.frombuffer(a,'<f4').astype('float64')-np.frombuffer(b,'<f4')
                sq+=np.dot(delta,delta);time.sleep(.012)
            assert sha.hexdigest()==m['sha']
        out.append(dict(arm=arm,batch=step,delta_l2=sq**.5,joint_preclip=m['grad_norm'],sft=sum(v['action']=='SFT' for v in m['visits'].values()),kind='saved endpoint difference'))
    for p in sorted((P2/'full_solution_sft').glob('step-*.json')):
        m=js(p);out.append(dict(arm='Phase2 SFT',batch=m['step'],delta_l2=m['adapter_delta_l2'],joint_preclip=m['gradient_norm'],sft=len(m['records']),kind='stored step metric'))
    put('available_update_norms.csv',out)
    for arm in ['A','B']:
        for p in sorted((D/'formal'/arm/'batches').glob('*/metrics.json')):
            m=js(p);ids=[i for i,v in m['visits'].items() if v['action']=='SFT']
            if len(ids)==1:nll.setdefault((arm,ids[0]),{})[m['round']]=m['components']['SFT'][0]
    rows=[dict(arm=a,id=i,r2_previsit=d[2],r3_previsit=d[3],change=d[3]-d[2]) for (a,i),d in nll.items() if len(d)==2]
    put('identifiable_demo_nll.csv',rows)
if __name__=='__main__':main()
