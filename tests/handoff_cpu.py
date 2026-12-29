"""Deterministic tests. No hardware access."""
from pathlib import Path
import sys,os,tempfile,runpy,fcntl,time,json
from unittest.mock import patch
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base))
from src.kbat import devices
from src.kbat.common import digest
from portable import handoff_wait as h
from research import split,smoke

def denied(fn,*args):
    try: fn(*args)
    except (OSError,ValueError,KeyError,RuntimeError):return
    raise AssertionError(fn)

assert not os.getenv('CUDA_VISIBLE_DEVICES') and __debug__
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    now=[0]
    def advance(sec):now[0]+=sec
    values=[]
    def q(field,limit):
        if field.startswith('compute'):return []
        return [['0','UUID','0','46068',*values.pop(0)]]
    with patch.dict(os.environ,dict(KBAT_DEVICE_LOCKS=tmp,CUDA_VISIBLE_DEVICES='0',NVIDIA_VISIBLE_DEVICES='all')),patch('time.monotonic',lambda:now[0]),patch('time.sleep',advance),patch.object(h,'query',q):
        good=('45540','0')
        values.extend([('36029','0'),good,('45540','1'),good,good,good])
        h.wait(devices,['0'],'test')
        assert not values and now[0]==10
        with open(root/'gpu-0.lock','a') as fd:
            fcntl.flock(fd,fcntl.LOCK_EX)
            values.append(good)
            denied(h.wait,devices,['0'],'held')
        values.extend([('45540','1')]*65)
        with patch.object(h,'log'):denied(h.wait,devices,['0'],'busy')
        assert 126<=now[0]<=130
        values[:]=[good]*3
        with patch.object(h,'query',side_effect=[[['0','UUID','0','46068',*good]],[['UUID','999999999']]]):
            denied(h.wait,devices,['0'],'external')
        h.install('test')
        once=devices.reserve
        h.install('test')
        assert devices.reserve is once
        with patch('subprocess.check_output',side_effect=['0,UUID,0,46068,45540,0','']*2) as called:
            with devices.reserve(1) as got:
                assert got==['0'] and called.call_count==4
                with open(root/'gpu-0.lock','a') as fd:
                    denied(fcntl.flock,fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not values
kit=Path(sys.argv[1])
sys.argv=['stage1.py','--kit',str(kit),'--isdpo-method',split.ARM]
ctrl=runpy.run_path(str(base/'research/stage1/stage1.py'))
assert ctrl["METHODS"]=={"grpo":1,"m1":1,"m1-f":2,split.ARM:2}
assert ctrl["parser"]().get_default("max_seconds")==7200
for m,n in ctrl["METHODS"].items():
    assert smoke.limits(m)["batches"]==n and ctrl["budget"](m,7200)==3600
try:ctrl["budget"]("grpo",200)
except ctrl["Blocked"] as e:assert "insufficient remaining" in str(e)
else:raise AssertionError("short window")
state={"stages":{"grpo":dict(batches=1,updates=1,status="TIMED_OUT",released=False)}}
ctrl["account"](state)
assert state["batches_committed"]==1
state["boundary_stage"]=dict(batches=1,updates=1)
ctrl["account"](state)
assert state["batches_committed"]==2
state["stages"][split.ARM]=dict(batches=2,updates=2)
ctrl["account"](state)
assert state["batches_committed"]==3
try:ctrl["account"](dict(stages={"grpo":dict(batches=2,updates=2)}))
except ctrl["Blocked"] as e:assert "budget overrun" in str(e)
else:raise AssertionError("overrun")
def busy():raise RuntimeError("busy or low framebuffer 7")
denied(ctrl["released"],busy,lambda:1,RuntimeError)
with patch("time.sleep"),patch("time.monotonic",side_effect=[0,1]):
    n=iter([None,True])
    assert ctrl["released"](lambda:next(n) or busy(),lambda:60,RuntimeError)
print("HANDOFF_ACCOUNTING_PASS")
