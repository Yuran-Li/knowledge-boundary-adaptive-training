"""Read-only plan resolver, restricted even when invoked from a live target."""
import os,sys,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cpu_isolate import restrict
from foundation import HERE,require,safe
from isd_assets import xdir
if __name__=='__main__':
    root,work,tree=map(safe,sys.argv[1:])
    require(tree==work/'trial' and work.is_relative_to(root/'stage0c/isdpo'),'unexpected install layout')
    restrict(root,HERE,work,readonly=True)
    subprocess.run([root/'runtime/env/bin/python','-IB',HERE/'isd_verify.py','variant-plan',tree],check=True,cwd=xdir(tree))
