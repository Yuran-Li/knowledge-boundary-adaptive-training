"""Passive counters for isolated copies. No torch import and no CUDA API calls when disabled."""
from contextlib import contextmanager
import os,time,json
from pathlib import Path
class Recorder:
    def __init__(self,root=None,cuda=None):
        self.root=Path(root) if root else None
        self.cuda=cuda
        self.live=[]
        self.deferred=[]
        self.meta=None
    def begin(self,batch,rank,role='trainer'):
        if self.root is None:return
        assert self.meta is None
        self.meta=dict(batch=batch,rank=rank,role=role,pid=os.getpid(),start_ns=time.monotonic_ns(),epoch_ns=time.time_ns())
    @contextmanager
    def span(self,stage,gpu=False):
        if self.meta is None:
            yield
            return
        pair=None
        if gpu and self.cuda is not None:
            pair=[self.cuda.Event(enable_timing=True) for _ in range(2)]
            pair[0].record()
        t=time.monotonic_ns()
        try:yield
        finally:
            stop=time.monotonic_ns()
            if pair:pair[1].record()
            self.live.append((stage,t,stop,pair))
    def finish(self,**kw):
        if not self.meta:return
        m=self.meta
        m.update(kw,stop_ns=time.monotonic_ns())
        if self.cuda is not None:
            m.update(peak_allocated_bytes=self.cuda.max_memory_allocated(),peak_reserved_bytes=self.cuda.max_memory_reserved())
        self.deferred.append((m,self.live))
        self.meta=None;self.live=[]
        self.flush()
    def flush(self,wait=False):
        while self.deferred:
            m,spans=self.deferred[0]
            events=[p[1] for _,_,_,p in spans if p]
            if events and wait:events[-1].synchronize() # once at shutdown, same current stream
            if any(not e.query() for e in events):return
            out=[]
            for key,start,stop,p in spans:
                out.append(dict(stage=key,offset_ms=(start-m['start_ns'])/1e6,wall_ms=(stop-start)/1e6,
                                cuda_stream_ms=p[0].elapsed_time(p[1]) if p else None))
            self.root.mkdir(parents=True,exist_ok=True)
            path=self.root/f"{m['role']}-{m['rank']}-{m['pid']}.jsonl"
            with path.open('a') as fp:fp.write(json.dumps(dict(**m,spans=out),allow_nan=False)+'\n')
            self.deferred.pop(0)
rec=Recorder(os.environ.get('EFF_TRACE') if os.environ.get('EFF_PROFILE')=='1' else None)
