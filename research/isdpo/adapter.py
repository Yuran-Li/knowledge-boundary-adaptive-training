"""Deployment overlay applied inside the original make(), before the new inputs.lock."""

from pathlib import Path

BASE = Path(__file__).resolve().parents[2]


def bind(platform, method="isdpo"):
    import variant, research as revisions

    opts = variant.options(method)
    if method == variant.MATCHED:
        revisions.ALLOWED = revisions.ALLOWED | {variant.EVAL}
    import isd_adapt as a
    from foundation import load, dump, sha, require, checked
    from isd_assets import xdir, BASE as old

    origin = a.adapt
    lock = load(BASE / "configs/research/native-b-v1.json")

    def overlay(root, tree, m, p, revision, snap, translate, smoke):
        require(
            revision != old and platform in ("lab", "vast"),
            "integrated fresh revision required",
        )
        origin(root, tree, m, p, revision, snap, translate, smoke)
        x = xdir(tree)
        checked(x / "reward_pin.json", lock["pin"])
        checked(
            x / "worktree/src/kbat/phase1_routing.py",
            lock["source"]["src/kbat/router_b.py"],
        )
        for path, h in lock["source"].items():
            checked(BASE / path, h)
        # Preserve the original key, pinned upstream inputs and worker sandbox.
        # Use exactly the baseline implementation, before entering Landlock.
        worker = x / "nm_worker_target.py"
        s = a.sub(
            worker.read_text(),
            "rule=digest(identity)",
            """rule=digest(identity)
shared=types.ModuleType('_kbat_shared')
shared.__path__=[str(Path(%r)/'src/kbat')]
sys.modules[shared.__name__]=shared
from _kbat_shared.baseline import native as n
assert n.P==identity['config']['parse'] and n.Q==identity['config']['verify']
assert sha(Path(n.__file__))==%r
""" % (str(BASE), lock["source"]["src/kbat/baseline/native.py"]),
        )
        worker.write_text(a.sub(s, "native=b.native(", "native=n.native("))
        p = load(x / "protocol.json")
        from isd_assets import ARM

        recipe = p["training"][ARM]
        require(all(recipe[k] == v for k, v in opts.items()), "method recipe mismatch")
        p["research_method"] = method
        p["mixed"] = (
            "kbat-grpo-v1" if method == variant.MATCHED else "isdpo-original-v1"
        )
        if method == variant.MATCHED:
            patch_matched(x, p, a.sub, opts)
        if platform == "lab":
            f = x / "common4.py"
            if hasattr(a, "GPU_FAMILIES"):
                lab = {k: v for k, v in a.GPU_FAMILIES.items()
                       if v == "NVIDIA RTX 6000 Ada Generation"}
                require(lab, "missing Lab GPU family")
                f.write_text(a.sub(f.read_text(), repr(a.GPU_FAMILIES), repr(lab)))
            else:  # Previously sealed L40S-only installers.
                f.write_text(a.sub(f.read_text(), "'L40S' in name", "'RTX 6000 Ada' in name"))
            p["topology"]["eligible"] = "NVIDIA RTX 6000 Ada Generation"
            p["pins"]["common4.py"] = sha(f)
        p["pins"][worker.name] = sha(worker)
        dump(x / "protocol.json", p)
        for f in ("migration.json", "preflight.json"):
            r = load(x / f)
            r["protocol_sha"] = sha(x / "protocol.json")
            if f == "migration.json":
                r["target_topology"] = p["topology"]
            dump(x / f, r)

    a.adapt = overlay


def patch_matched(x, p, sub, opts):
    from foundation import sha

    def change(name, *pairs):
        f = x / name
        text = f.read_text()
        for old, new in pairs:
            text = sub(text, old, new)
        compile(text, str(f), "exec")
        f.write_text(text)
        p["pins"][name] = sha(f)

    change(
        "audit.py",
        (
            "(int(ys[draw])-statistics.mean(rewards))",
            "__import__('src.kbat.g8',fromlist=['decision']).decision(ys,a).advantage[draw]",
        ),
        ("not cfg['grpo']['std_normalization']", "cfg['grpo']==" + repr(opts["grpo"])),
        ("Omni 8192 Avg@2 I-SDPO-1024 minus", "Omni 8192 Avg@2 I-SDPO-KBAT-1024 minus"),
    )
    change(
        "common4.py",
        (
            " and p['eval_mode']==MODE",
            " and p['research_method']=='isdpo-kbat' and p['mixed']=='kbat-grpo-v1' and p['eval_mode']==MODE",
        ),
    )
    p["primary"] = "Omni 8192 Avg@2 I-SDPO-KBAT-1024 minus GRPO-only-1024"
    change(
        "probe.py",
        (
            "costs.append((-(a-a.detach()).exp()*w[1]).mean()/denom[j])",
            """frozen=bi.reference_hidden(net,hidden,x,y)
   with torch.no_grad():
    ref=head(frozen).float().log_softmax(1).gather(1,torch.tensor(y,device=z.device)[:,None]).flatten()
   net.train()
   costs.append(bi.rl(a,w[1],ref)[0].mean()/denom[j])""",
        ),
    )
    change(
        "grad_tables.py",
        (
            "old_pos=r['pos']/(s+1e-6),old_neg=r['neg']/(s+1e-6)",
            "old_pos=r['pos'],old_neg=r['neg']",
        ),
    )
    change(
        "report.py",
        ("# Qwen I-SDPO-1024", "# Qwen I-SDPO-KBAT (matched GRPO)"),
        ("，I-SDPO {value", "，I-SDPO-KBAT {value"),
    )
    change(
        "analysis.py",
        (
            "def table(f,rows):",
            """def table(f,rows):
 if f=="results.csv":
  rows=[dict(r,research_method="isdpo-kbat" if r["arm"] in ARMS else r["arm"]) for r in rows]""",
        ),
    )
    # This adapter is only for the old synthetic gate harness (never for a model).
    change(
        "test_cpu.py",
        (
            " def get_output_embeddings(self):",
            """ def disable_adapter(self):
  import contextlib
  @contextlib.contextmanager
  def disabled():
   self.off=True
   try: yield
   finally: self.off=False
  return disabled()
 def get_output_embeddings(self):""",
        ),
        (
            "self.adapter[input_ids].cumsum(1)",
            "self.adapter[input_ids].cumsum(1)*(0 if getattr(self,'off',False) else 1)",
        ),
        (
            "cfg['grpo']['std_normalization']==False",
            "cfg['grpo']==" + repr(opts["grpo"]),
        ),
        (
            "==(.875,)+(-.125,)*7",
            "==tuple(x/(math.sqrt(1/8)+1e-6) for x in (.875,)+(-.125,)*7)",
        ),
        (
            "parts.append((False,-(cur-cur.detach()).exp()*w[1]/(m*N)))",
            """ref=net.head(torch.zeros_like(hidden(net,x,y))).log_softmax(1)[range(len(y)),y].detach()
    d=ref-cur
    parts.append((False,(-(cur-cur.detach()).exp()*w[1]+.001*(d.exp()-d-1))/(m*N)))""",
        ),
    )
    change(
        "verify_grad.py",
        (
            "close(v['rms'],math.sqrt(j*(m-j))/m)",
            "close(v['rms'],math.sqrt(j*(m-j))/m/(math.sqrt(j*(m-j)/(m*(m-1)))+1e-6))",
        ),
    )
