"""CPU-only admission and retry regression checks. No model, GPU or scheduler calls."""
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import redirect_stdout
import io, os, subprocess
import run5 as r

def tests(folder):
    (folder/'logs').mkdir()
    with patch.object(r,'available',side_effect=[[],['2'],[],['3'],['3']]),patch.object(r.time,'sleep') as nap:
        assert r.devices(1)==['3']
        assert [e.args[0] for e in nap.call_args_list]==[30,5,30,5]
    with patch.dict(os.environ,{'PHASE6A_SMOKE_CANDIDATE':'2','CUDA_VISIBLE_DEVICES':'2'}):
        with patch.object(r,'idle_devices',return_value=[]):
            try:r.available()
            except SystemExit as e:assert e.code==os.EX_TEMPFAIL
            else:raise AssertionError('GPU now busy')
        with patch.object(r,'idle_devices',return_value=['2']):assert r.available()==['2']
    with patch.object(r,'devices',side_effect=[['2'],['3'],['1'],['7'],['4']]),patch.object(r.subprocess,'run',
            side_effect=[subprocess.CompletedProcess([],n) for n in [75,75,75,75,0]]) as runner:
        r.smoke_test()
        assert runner.call_count==5
        assert all(a.kwargs['env']['CUDA_VISIBLE_DEVICES']==a.kwargs['env']['PHASE6A_SMOKE_CANDIDATE'] for a in runner.call_args_list)
    with patch.object(r,'devices',return_value=['1']),patch.object(r.subprocess,'run',return_value=subprocess.CompletedProcess([],1)) as runner:
        try:r.smoke_test()
        except RuntimeError as e:assert 'gpu-test failed' in str(e) and runner.call_count==1
        else:raise AssertionError('failed assertion swallowed')
    path=folder/'logs/formal-D-gen-1.log'
    def train_sim(failures):
        messages=iter(failures)
        def simulate(tag,cmd,ds,env):
            assert env==dict(CUDA_VISIBLE_DEVICES='0,1,2,3',GEN_GPUS='4,5,6,7')
            msg=next(messages,None)
            if msg is not None:
                with path.open('a') as f:print(msg,file=f)
                raise RuntimeError('formal failed')
        with patch.object(r,'devices',return_value=list('01234567')),patch.object(r,'run',side_effect=simulate) as sim:
            try:r.train('formal','D',4)
            except RuntimeError:return False,sim.call_count
            return True,sim.call_count
    assert train_sim(['generation GPU was acquired by another workload during startup']*5)==(True,6)
    assert train_sim(['unrelated failure'])==(False,1)
    assert train_sim(['No available memory for the cache blocks']*4)==(False,3)

if __name__=='__main__':
    assert {p.name:r.base.digest(p) for p in r.OUT.glob('*.py') if p.name not in {'analysis6.py','training_audit.py','run5.py'}}==r.load(r.OUT/'frozen_code.json')
    with TemporaryDirectory() as tmp,patch.object(r,'OUT',Path(tmp)),patch.object(r.time,'sleep'),redirect_stdout(io.StringIO()):
        tests(Path(tmp))
    print('PASS: GPU recheck, smoke requeue, rediscovery, training contention, failure propagation, cache retry limit, frozen hashes')
