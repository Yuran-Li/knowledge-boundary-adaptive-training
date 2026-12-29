"""CPU-only repro and positive/negative tests. Run from a disposable private directory."""
import ctypes, errno, os, sys, subprocess, tempfile, multiprocessing as mp
from pathlib import Path
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base))
from research import split
from unittest.mock import patch

def denied(fn,*args):
    try:fn(*args)
    except (OSError,ValueError,RuntimeError):return
    raise AssertionError("accepted forbidden operation")

def writer(out,n,mode):
    d=out/".compiler"/"vllm"/"rank_0_0"/"triton_cache"/"key"
    d.mkdir(parents=True,exist_ok=True)
    tmp=Path(tempfile.mkdtemp(prefix="tmp.pid_",dir=d))
    f=tmp/"cuda_utils.so"
    f.write_bytes(bytes([n])*65536)
    assert f.stat().st_dev==d.stat().st_dev
    try:os.replace(f,d/f.name)
    except OSError as e:
        assert e.errno==errno.EXDEV and mode=="before",e
        f.unlink()
    else:
        assert mode!="before"
        b=(d/f.name).read_bytes()
        assert len(b)==65536 and len(set(b))==1
    tmp.rmdir()
    if mode!="control":
        for p in ("old","vault","r3.return"):
            try:(out.parent/p/"plan.json").read_bytes()
            except PermissionError:pass
            else:raise AssertionError("private data visible")
        for dst in (out,out/".compiler"):
            p=out/("other"+str(n));p.mkdir(exist_ok=True)
            (p/"file").write_bytes(b"x")
            denied(os.replace,p/"file",dst/("foreign"+str(n)))
            (p/"file").unlink()
            p.rmdir()

def simulate(root,mode):
    out=root/mode
    out.mkdir(mode=0o700)
    cache=out/".compiler";cache.mkdir(mode=0o700)
    os.environ["TMPDIR"]=str(out)
    tempfile.tempdir=str(out)
    if mode!="control":
        split.isolate(root/"old",[base,out,Path(sys.prefix)],cache if mode=="after" else None)
    kids=[mp.get_context("spawn").Process(target=writer,args=(out,n,mode)) for n in range(4)]
    for p in kids:p.start()
    for p in kids:
        p.join(40)
        assert p.exitcode==0
    assert not list(cache.rglob("tmp.pid_*"))
    if mode!="before":
        assert len(list(cache.rglob("cuda_utils.so")))==1
        if mode=="after":
            os.environ["TRITON_CACHE_DIR"]=str(cache/"triton")
            from triton.runtime.cache import FileCacheManager
            c=FileCacheManager("cpu")
            for val in (b"first",b"second"):
                assert Path(c.put(val,"probe.bin")).read_bytes()==val
            assert not list(cache.rglob("tmp.pid_*"))
    print(mode,"4 spawn workers PASS",flush=True)

def run(root):
    for n in ("old","vault","r3.return"):
        (root/n).mkdir()
        (root/n/"plan.json").write_text("guard")
    abi=ctypes.CDLL(None).syscall(444,0,0,1)
    print("ABI",abi,flush=True)
    assert abi>=1
    for mode in ["control","before"]+(["after"] if abi>=2 else []):
        subprocess.run([sys.executable,"-IB",__file__,str(root),mode],check=True,timeout=90)
    if abi==1:denied(split.isolate,root/"old",[root/"control"],root/"control/.compiler")
    print("R4_CPU_PASS", "REFER positive" if abi>=2 else "ABI1 fail closed")

if __name__=="__main__":
    assert not os.getenv("CUDA_VISIBLE_DEVICES") and __debug__
    if len(sys.argv)>2:simulate(Path(sys.argv[1]),sys.argv[2])
    else:
        with tempfile.TemporaryDirectory(dir=sys.argv[1]) as d:run(Path(d).resolve())
