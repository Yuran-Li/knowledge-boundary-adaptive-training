"""Produce an independently named, bounded entry from the exact locked trainer."""
from foundation import checked,require
import difflib
BASE_SHA='862e632fbe32435edb9732b571ac35242c4c7dabaa3899a58ea80bc8c2f21c87'
def derive(base):
    checked(base,BASE_SHA)
    old=base.read_text()
    before='    fleet = Fleet(devices, True, params, ck["ranks"] if commits else None)\n'
    step='            check(not (dest / "PAUSE").exists(), "paused between steps")\n'
    suffix='    if not updates:\n        write(dest / "ZERO_UPDATES.json"'
    require(all(old.count(x)==1 for x in (before,step,suffix)),'unknown trainer structure')
    # Drop the entire official export tail, including complete.json.
    src=old[:old.index(suffix)]
    src=src.replace(before,'''    from limits import permit, budget
    limits = budget(**read(dest.parents[4] / "smoke-limits.json"))
    check(not GEMMA and end == cfg["steps"] == 64 and cfg["batch"] * cfg["G_route"] == 128, "unexpected protocol")
    if commits:
        check(len(commits) <= limits["batches"] and updates <= limits["updates"], "reload cursor")
        return dict(phase="reload", version=version, steps=len(commits), updates=updates)
    completed = 0
'''+before)
    src=src.replace(step,'''            if not permit(limits, completed, updates):
                break
            check(step == completed + 1 and step <= 2, "batch cursor")
'''+step)
    boundary='            version = after\n    finally:\n        fleet.close()\n'
    require(src.endswith(boundary),'unexpected commit boundary')
    src=src.replace(boundary,boundary.replace('    finally:', '            completed = step\n    finally:'))
    src+='''    check(1 <= completed <= 2 and updates <= 2, "smoke bounds")
    diagnostics(dest, cfg, completed)
    return dict(phase="bounded", version=version, steps=completed, updates=updates)
'''
    compile(src,'stage0c_smoke.py','exec')
    require('complete.json",' not in src and 'bind_model(MODEL' not in src and 'opt.step()' in src,'unsafe export')
    # Everything preceding and including the actual update and save must stay byte-identical.
    for start,end in [(step,'            version = after\n'),('    net, params, probe, ref = setup()\n', '    if commits:\n        check(\n            opt.param_groups')]:
        require(old[old.index(start):old.index(end)]==src[src.index(start):src.index(end)],'science drift')
    return src

def diff(path):
    return ''.join(difflib.unified_diff(path.read_text().splitlines(True),derive(path).splitlines(True),
                    'src/kbat/baseline/runtime.py','smoke-only/src/kbat/baseline/stage0c_smoke.py'))
