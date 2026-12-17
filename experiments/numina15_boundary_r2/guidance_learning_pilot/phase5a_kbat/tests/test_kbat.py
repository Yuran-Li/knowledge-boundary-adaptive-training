import copy,math,sys,unittest,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from routing import action,initial,plan,commit
from objectives import advantages,kl,grpo,response,weights
from data5 import config,schedule,seed
Z=[0]*8;M=[0,1]*4;H=[1]*8
class KBAT(unittest.TestCase):
 def state(self):return initial(['x','y','r'],['r'])
 def sequence(self,seq):
    st=self.state();res=[]
    for j,r in enumerate(seq):
        v,p,c,picks=plan(st,['x'],{'x':r},{'r':[1],'x':[1]},'B',42);res.append(v['x']['action']);commit(st,v,p,c,j+1,res[-1]!='SKIP')
    return res,st
 def test_all_counts(self):
    for s in range(9):
     for prev in [0,1,2]:
      self.assertEqual(action([1]*s+[0]*(8-s),prev)[1],('SKIP' if s==8 else 'RLVR' if s else 'SFT' if prev else 'OPSD'))
 def test_first_zero(self):self.assertEqual(self.sequence([Z])[0],['OPSD'])
 def test_repeated_failure(self):self.assertEqual(self.sequence([Z,Z,Z])[0],['OPSD','SFT','SFT'])
 def test_switch(self):
    for s,expected in [([Z,M],['OPSD','RLVR']),([Z,Z,M],['OPSD','SFT','RLVR']),([M,Z],['RLVR','OPSD']),([H,M],['SKIP','RLVR'])]:self.assertEqual(self.sequence(s)[0],expected)
 def test_skips(self):
    _,s=self.sequence([H,H]);self.assertEqual(s['updates'],0);self.assertEqual(s['progress'],2)
 def test_pool(self):
    st=self.state()
    for j,r in enumerate([M,H,Z]):
     v,p,c,_=plan(st,['r'],{'r':r},{'r':[1]},'B',42);self.assertEqual('r' in p,r==H);commit(st,v,p,c,j+1,r!=H)
 def test_retention(self):
    st=self.state();st['history']['x']=[{'action':'OPSD'}]
    for arm,n in [('B',1),('A',0)]:
     v,p,c,chosen=plan(st,['x'],{'x':Z},{'r':[0,1]},arm,42);self.assertEqual(len(chosen),n);self.assertTrue(all(i=='r' for i,j in chosen))
    st['pool']=[];self.assertFalse(plan(st,['x'],{'x':Z},{},'B',1)[3])
 def test_protected_ids(self):
    self.assertRaises(KeyError,plan,self.state(),['synthetic-outside-roster'],{'synthetic-outside-roster':H},{},'B',42)
 def test_group_normalization(self):
    v=advantages([1]+[0]*7);self.assertAlmostEqual(float(v.mean()),0,places=6);self.assertAlmostEqual(float(v.std()),1,places=5)
 def test_constant_groups(self):
    for r in [Z,H]:
     l=torch.randn(8,requires_grad=True);pg,k=grpo(l,l.detach(),l.detach(),advantages(r));pg.sum().backward();self.assertTrue(torch.equal(l.grad,torch.zeros(8)))
 def test_clip_and_k3(self):
    l=torch.tensor([1.,-1.]);pg,k=grpo(l,torch.zeros(2),torch.zeros(2),torch.tensor([1.,-1.]))
    torch.testing.assert_close(pg,torch.tensor([-1.2,.8]));torch.testing.assert_close(k,(-l).exp()+l-1)
 def test_alignment_and_prompt_mask(self):
    s=torch.arange(8.).reshape(1,8,1).requires_grad_();h=response(s,4,3);torch.testing.assert_close(h.flatten(),torch.tensor([3.,4.,5.]));h.sum().backward()
    self.assertEqual(s.grad.flatten().tolist(),[0,0,0,1,1,1,0,0])
 def test_kl_directions(self):
    a=torch.tensor([[1.,3.,-1.]],requires_grad=True);b=torch.tensor([[2.,0.,1.]],requires_grad=True)
    for forward in [True,False]:
     aa,bb=(b,a) if forward else (a,b)
     ref=torch.distributions.kl_divergence(torch.distributions.Categorical(logits=aa.double()),torch.distributions.Categorical(logits=bb.double()))
     torch.testing.assert_close(kl(a,b,forward).double(),ref,rtol=1e-5,atol=1e-6);kl(a,b,forward).sum().backward()
     self.assertIsNone(b.grad)
 def test_kl_identical(self):
    x=torch.randn(4,12);torch.testing.assert_close(kl(x,x,True),torch.zeros(4))
 def test_prompt_sft(self):
    from data5 import formatted,manifest,MODEL
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True);r=manifest()[0];x,h,y=formatted(tok,r)
    self.assertEqual(tok.decode(y,skip_special_tokens=False,clean_up_tokenization_spaces=False),r['solution']+tok.eos_token+'\n');self.assertNotEqual(x,h)
 def test_joint_gradient(self):
    acts=['RLVR','OPSD','SFT','SFT','SKIP'];w=weights(acts,[('r',0)],config());p=torch.tensor(2.,requires_grad=True)
    ref=((p+2*p+3*p+4*p)/4+2/4*5*p);ref.backward();g=p.grad.clone();p.grad=None
    for kind,x in zip(['RLVR','OPSD','SFT','SFT','RET'],[1,2,3,4,5]):(w[kind]*x*p).backward()
    torch.testing.assert_close(p.grad,g)
 def test_empty(self):self.assertFalse(any(weights(['SKIP'],[],config()).values()))
 def test_interrupt(self):
    s=self.state();old=copy.deepcopy(s);v,p,c,_=plan(s,['x'],{'x':Z},{},'B',42);self.assertRaises(ValueError,commit,s,v,p,c,1,False);self.assertEqual(s,old)
 def test_unknown_reward(self):self.assertRaises(ValueError,action,[None]+[0]*7,0)
 def test_round_schedule(self):
    x=schedule(range(2000));self.assertEqual(x,schedule(range(2000)));self.assertNotEqual(x[0],x[1]);self.assertTrue(all(sorted(a)==list(range(2000)) for a in x))
    self.assertEqual(len({seed(r,b,j) for r in range(3) for b in range(250) for j in range(64)}),48000)
 def test_resume_and_branch(self):
    p=torch.nn.Parameter(torch.tensor([1.]));o=torch.optim.AdamW([p],lr=.01)
    _,s=self.sequence([Z]);(p**2).sum().backward();o.step();o.zero_grad()
    snap=copy.deepcopy((s,p.detach(),o.state_dict()));states=[]
    for arm in 'AB':
     q=torch.nn.Parameter(snap[1].clone());opt=torch.optim.AdamW([q]);opt.load_state_dict(copy.deepcopy(snap[2]))
     st=copy.deepcopy(snap[0]);v,pool,c,_=plan(st,['x'],{'x':Z},{'r':[1]},arm,42);self.assertEqual(v['x']['action'],'SFT')
     (q**2).sum().backward();opt.step();commit(st,v,pool,c,2,True);states.append((q.detach(),st))
    torch.testing.assert_close(states[0][0],states[1][0]);self.assertEqual(snap[0]['progress'],1);self.assertEqual(states[0][1]['updates'],2)
if __name__=='__main__':unittest.main(verbosity=2)
