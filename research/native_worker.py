"""Install the durability hooks before entering the unchanged baseline CLI."""

from pathlib import Path
import sys, os, runpy, json

repo = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo))
if __name__ == "__mp_main__" and os.environ.get("KBAT_ENGINE_CHILD") == "1":
    from src.kbat.engine import compatibility

    compatibility()
if __name__ == "__main__":
    attempt = Path(sys.argv.pop(1))
    o = json.loads((attempt / "request.json").read_bytes())
    assert (
        o["token"] == os.environ["KBAT_STAGE0C_JOB"] == attempt.name
        and o["formal"]
        and o["model"] == "qwen3-4b"
    )
    os.environ["KBAT_1024_MODEL"] = o["model"]
    from portable.handoff_wait import install
    install("native")
    from src.kbat.baseline import runtime
    from research.worker_hook import attach

    attach(runtime, o["continuity"])
    runpy.run_path(str(repo / "scripts/kbat.py"), run_name="__main__")
