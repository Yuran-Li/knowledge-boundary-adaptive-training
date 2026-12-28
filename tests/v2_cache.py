"""Run inside a disposable derived checkout. No new score or probability permitted."""

import sys, os, runpy, subprocess
from pathlib import Path

tree = Path(sys.argv[1])
(x,) = (tree / "runs/research").glob("*isdpo*")
sys.path.insert(0, str(x))
assert __debug__ and sys.flags.isolated and os.environ["CUDA_VISIBLE_DEVICES"] == ""
import common4 as c
import train_score


def forbid(*args, **kw):
    raise AssertionError("cache miss, historical regrading forbidden")


train_score.execute = forbid
p = c.protocol()
assert p["research_method"] in ("isdpo", "isdpo-kbat")
runpy.run_path(str(x / "reuse.py"), run_name="__main__")
for args in (("audit.py", "--wiring"), ("test_cpu.py",)):
    subprocess.run([sys.executable, "-IB", x / args[0], *args[1:]], cwd=x, check=True)
