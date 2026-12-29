"""Select by ATen path before measurement. No result-driven fallback."""
import hashlib,json,os,sys
from pathlib import Path
from unittest.mock import patch
base=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(base),str(base/"tests")]
from research import accept
import runpy,torch

assert __debug__ and os.getenv("CUDA_VISIBLE_DEVICES")==""
cap=torch.backends.cpu.get_cpu_capability()
assert cap==sys.argv[1]
def cpu(flags,value):
    with patch.object(Path,"read_text",return_value="flags : "+flags),patch.object(torch.backends.cpu,"get_cpu_capability",return_value=value):
        return accept.capability()

assert cpu("avx2","AVX2")=="AVX2"
assert cpu("avx2 avx512f","AVX512")=="AVX512"
for flags,value in [("avx2","UNKNOWN"),("avx2","AVX512"),("avx2 avx512f","AVX2")]:
    try:cpu(flags,value)
    except ValueError:continue
    raise AssertionError("accepted wrong CPU")
want=accept.PROFILES[cap]
result=runpy.run_path(str(base/"tests/regression1024.py"))["numerical"]()
actual=hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()
assert actual==want and not torch.cuda.is_initialized(),actual
print(cap,actual,"CPU_PASS")
