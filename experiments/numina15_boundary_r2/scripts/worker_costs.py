"""Track device-reservation wall time for one local multi-GPU evaluation launch."""
from concurrent.futures import ThreadPoolExecutor
import json
import time

def finish(out,processes,started,devices):
    def wait_one(item):
        child,t0,device=item
        code=child.wait()
        return dict(pid=child.pid,device=device,elapsed_seconds=time.monotonic()-t0,return_code=code)
    with ThreadPoolExecutor(max_workers=len(devices)) as executor:
        results=list(executor.map(wait_one,zip(processes,started,devices,strict=True)))
    record=dict(workers=results,gpu_hours=sum(r['elapsed_seconds'] for r in results)/3600)
    (out/f'resources-{time.time_ns()}.json').write_text(json.dumps(record,indent=2)+'\n')
    return [r['return_code'] for r in results]
