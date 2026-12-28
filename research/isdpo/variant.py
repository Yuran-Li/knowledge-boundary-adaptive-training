"""Reviewed changes applied to the private, reconstructed I-SDPO tree only."""

from pathlib import Path
import json, hashlib, subprocess, tempfile, os

BASE = Path(__file__).resolve().parents[2]
EVAL = "src/kbat/evaluation/g8_level1.py"
MATCHED = "isdpo-kbat"
ORIGINAL = "isdpo"


def options(method):
    if method not in (MATCHED, ORIGINAL):
        raise ValueError("unknown I-SDPO recipe")
    return json.loads((BASE / ("configs/research/" + method + ".json")).read_bytes())


def sub(src, before, after):
    if src.count(before) != 1:
        raise ValueError("unexpected I-SDPO source boundary: " + before[:45])
    return src.replace(before, after)


def compose_worker(repo, method):
    opts = options(method)
    matched = method == MATCHED
    src = repo / "src/kbat"
    g = src / "g8.py"
    mixed = "kbat-grpo-v1" if matched else "isdpo-original-v1"
    gs = g.read_text()
    if matched:
        gs = sub(gs, 'method_id=RUN+"/"+arm', "method_id=" + repr(opts["method_id"]))
        gs = sub(
            gs,
            'grpo=dict(old="same pre-update actor logprob detached",ratio=[0.8,1.2],std_normalization=False,negative_dual_clip=None,reference_kl=None)',
            'grpo=old["grpo"]',
        )
        gs = sub(
            gs,
            'return decide(rewards, "I-SDPO")',
            """# B/1 owns the only normalization. The zero-group policy remains SDPO.
    values = tuple(map(str,rewards))
    return decide(values, "I-SDPO" if values==("0",)*8 else "GRPO-only")""",
        )
        gs = sub(
            gs,
            "    q=ROOT.parent.parent/",
            "    if step != 1: return\n    q=ROOT.parent.parent/",
        )
        e = repo / EVAL
        ev = sub(
            e.read_text(),
            'method_id=EXTENDED + "/" + epoch',
            "method_id=" + repr(opts["method_id"]),
        )
        ev = sub(ev, 'EXTENDED+"/I-SDPO-1024"', repr(opts["method_id"]))
        e.write_text(ev)
    gs = sub(
        gs,
        "    _, order, files = dataset(cfg)",
        """    check(cfg["grpo"] == %r and cfg["method_id"] == %r, "wrong mixed contract")
    _, order, files = dataset(cfg)"""
        % (opts["grpo"], opts["method_id"]),
    )
    g.write_text(gs)
    # The isolated backend cannot import the outer checkout. Embed the exact reviewed
    # module verbatim in this Git-tracked worker, inside the existing code seal.
    kernel = (BASE / "src/kbat/grpo.py").read_text()
    h = hashlib.sha256(kernel.encode()).hexdigest()
    b = src / "bikl.py"
    text = b.read_text()
    start = text.index("TOL=")
    text = text[:start] + "# BEGIN SHARED GRPO\n" + kernel + """# END SHARED GRPO
from pathlib import Path
import hashlib
MIXED = %r
def verify_mixed():
 path=ROOT/'src/kbat/bikl.py'
 assert Path(__file__).resolve()==path==Path(policy.__code__.co_filename).resolve()
 code=path.read_bytes().split(b'# BEGIN SHARED GRPO\\n',1)[1].split(b'# END SHARED GRPO',1)[0]
 assert hashlib.sha256(code).hexdigest()==%r
 assert MIXED==%r and sha(path)==read(X/'protocol.json')['code']['src/kbat/bikl.py']
verify_mixed()
def rl(lp,adv,ref=None):
 return policy(MIXED,lp,lp.detach(),ref,adv)[:2]
""" % (mixed, h, mixed) + text[start:]
    text = sub(
        text,
        " net.train()\n st=hidden",
        """ if not sd and MIXED==STANDARD:
  assert x==h and teacher is None and lp is None
  frozen=reference_hidden(net,hidden,x,y)
 net.train()
 st=hidden""",
    )
    text = sub(
        text,
        "pos,r=rl(cur,w[1]);hits",
        """ref=None
   if MIXED==STANDARD:
    with torch.no_grad():
     ref=head(frozen[sl]).float().log_softmax(-1).gather(1,act).flatten()
   pos,r=rl(cur,w[1],ref);hits""",
    )
    text = sub(text, "def advantages(grades):", "def advantages(grades,plans):")
    text = sub(
        text,
        "a=np.array([int(v)-c/m for v in r if v in ('0','1')])",
        "a=np.array([v for v in plans[i].advantage if v is not None])",
    )
    text = sub(
        text,
        "div=divisors(jobs);adv=advantages(grades)",
        """from .g8 import decision, ARMS
 plans=[decision(grades[i:i+8],ARMS[0]) for i in range(0,128,8)]
 div=divisors(jobs);adv=advantages(grades,plans)""",
    )
    text = sub(
        text,
        "==int(grades[j])-group.count('1')/(group.count('0')+group.count('1'))",
        "==plans[j//8].advantage[j%8]",
    )
    text = sub(text, "g=dict(attempt=uid", "g=dict(mixed=MIXED,attempt=uid")
    b.write_text(text)
    for f in (g, b, repo / EVAL):
        compile(f.read_bytes(), str(f), "exec")


def matched_plan(old, rev):
    from foundation import uid, require

    opts = options(MATCHED)
    require(
        old["config_sha"]
        == "39d1c97d1078df35884dce798de72749e11baa062d170ce4648bc1b861acb26e",
        "untrusted I-SDPO base",
    )
    c = old["config"] | opts
    require(
        c
        == dict(
            old["config"], method_id=opts["method_id"], grpo=old["logical"]["grpo"][0]
        ),
        "non-Mixed change",
    )
    delta = dict(old["logical"])
    del delta["grpo"]
    delta["method_id"] = [delta["method_id"][0], c["method_id"]]
    return dict(old, config=c, config_sha=uid(c), logical=delta, code=rev)


def install_matched(root, pack, checksum):
    """Same sandbox as 0D, accepting exactly one fully specified plan delta."""
    import research as r
    from foundation import checked, load, dump, require, lock, env, HERE
    from isd_assets import cat, make, ARM

    checked(pack, checksum)
    payload = load(pack)
    fd = lock(root / "stage0c/control.lock")
    try:
        store = cat(root) / "revisions"
        store.mkdir(exist_ok=True)
        out = store / (payload["revision"] + ".json")
        require(not out.exists(), "conflicting revision")
        with tempfile.TemporaryDirectory(dir=cat(root)) as tmp:
            work = Path(tmp)
            tree = work / "trial"
            x = make(root, tree, original=True)
            r.apply(x / "worktree", payload)
            cmd = ["/usr/bin/python3", "-IB", HERE / "isd_sandbox.py", root, work, tree]
            actual = json.loads(
                subprocess.check_output(cmd, env=env(root, work), cwd=work, timeout=180)
            )
            expected = matched_plan(load(x / (ARM + ".json")), payload["revision"])
            require(actual == expected, "matched plan outside exact whitelist")
            dump(out, dict(payload, plan=actual, source_sha256=checksum))
    finally:
        os.close(fd)
