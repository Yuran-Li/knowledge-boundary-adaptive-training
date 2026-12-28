"""Build a content-reproducible, reviewed Stage 0D revision, retaining its controller."""

import json, os, sys, subprocess as sp
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]


def compose(repo, method="isdpo"):
    src = repo / "src/kbat"
    router = (BASE / "src/kbat/router_b.py").read_text()
    (src / "phase1_routing.py").write_text(router)
    g = src / "g8.py"
    s = g.read_text().replace(
        "import route as phase1, terms", "import decide, terms, divisors"
    )
    s = s[: s.index("def decision(")] + """def decision(rewards,arm):
    check(arm in ARMS,"unknown I-SDPO arm")
    return decide(rewards, "I-SDPO")


""" + s[s.index("def route(") :]
    s = s[: s.index("def divisors(")] + s[s.index("def bind(") :]
    g.write_text(s)
    f = src / "bikl.py"
    s = f.read_text()
    opts = json.loads((BASE / "configs/research/isdpo.json").read_text())
    kernel = Path(__file__).with_name("kernel.py").read_text()
    s = s[: s.index("TOL=")] + kernel + "\n" + s[s.index("def flat(") :]
    s = s[: s.index("def ema_update(ema,student):")] + s[s.index("def distance(") :]
    s = s.replace(
        "terms(t,z,lt,lr,diag)",
        "terms(t,z,lt,lr,diag,is_max=%r,entropy_beta=%r)"
        % (opts["is_max"], opts["entropy_beta"]),
    )
    s = s.replace("student,alpha=.05", "student,alpha=" + repr(opts["ema_new"]))
    f.write_text(s)
    import variant

    variant.compose_worker(repo, method)


def install(root, scratch, compare=False, platform="vast", method="isdpo"):
    sys.path.insert(0, str(BASE / "research/isdpo"))
    import variant

    variant.options(method)
    sys.path.insert(0, str(BASE / "research"))
    import bindings

    bindings.check_files(BASE)
    sys.path.pop(0)
    tools = root / "tools/portable"
    sys.path.insert(0, str(tools))
    import isd_assets as ia, research as revisions
    from foundation import git, sha, require, load
    from cli import verify_tool

    verify_tool()
    scratch.mkdir(parents=True, exist_ok=False)
    w = scratch / "edit"
    ia.checkout(root, w)
    compose(w, method)
    if method == variant.MATCHED:
        revisions.ALLOWED = revisions.ALLOWED | {variant.EVAL}
    git(
        w,
        "add",
        "--",
        "src/kbat/bikl.py",
        "src/kbat/phase1_routing.py",
        "src/kbat/g8.py",
        variant.EVAL,
    )
    env = dict(
        os.environ,
        GIT_AUTHOR_DATE="2026-12-28T00:00:00Z",
        GIT_COMMITTER_DATE="2026-12-28T00:00:00Z",
    )
    sp.run(
        [
            "git",
            "-C",
            w,
            "-c",
            "user.name=KBAT",
            "-c",
            "user.email=build@localhost",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            "Shared Router B and I-SDPO kernels",
        ],
        env=env,
        check=True,
    )
    pack = scratch / "delta.json"
    info = revisions.export(w, pack)
    rev = info["revision"]
    if not (ia.cat(root) / "revisions" / (rev + ".json")).exists():
        installer = (
            variant.install_matched if method == variant.MATCHED else revisions.install
        )
        installer(root, pack, info["sha256"])
    saved = revisions.get_revision(root, rev)
    require(saved["source_sha256"] == sha(pack), "conflicting installed revision")
    info.update(method=method)
    require(
        all(saved[k] == v for k, v in load(pack).items()), "revision payload mismatch"
    )
    if method == variant.MATCHED:
        old = load(ia.xdir(ia.cat(root) / "reference") / (ia.ARM + ".json"))
        require(saved["plan"] == variant.matched_plan(old, rev), "matched plan changed")
        import adapter

        adapter.bind(platform, method)
        trial = scratch / "integrated"
        ia.make(root, trial, rev)
        ia.sealed(trial, rev)
        actual = ia.readcheck(root, trial, "plan")
        require(
            actual["config_sha"] == saved["plan"]["config_sha"]
            and actual["code"] == rev,
            "matched plan drift",
        )
        if compare:
            bounded = scratch / "bounded"
            ia.make(root, bounded, rev, smoke=True)
            ia.sealed(bounded, rev, True)
            require(
                ia.readcheck(root, bounded)["config"] == actual["config"], "smoke drift"
            )
        return dict(
            info,
            config_sha=actual["config_sha"],
            platform=platform,
            plan_difference=["code", "method_id", "grpo"],
        )
    require(
        saved["plan"]["config_sha"]
        == "39d1c97d1078df35884dce798de72749e11baa062d170ce4648bc1b861acb26e",
        "I-SDPO plan changed",
    )
    if compare:
        sys.path.insert(0, str(BASE / "research/isdpo"))
        import adapter

        adapter.bind(platform)
        trial = scratch / "integrated"
        x = ia.make(root, trial, rev)
        ia.sealed(trial, rev)
        actual = ia.readcheck(root, trial, "science")
        prior = ia.readcheck(root, ia.cat(root) / "reference", "science")
        old = load(ia.xdir(ia.cat(root) / "reference") / (ia.ARM + ".json"))
        from foundation import uid

        require(
            saved["plan"] == dict(old, code=rev)
            and actual["plan"] == uid(saved["plan"])
            and prior["plan"] == uid(old),
            "plan provenance",
        )
        require(
            len(actual) == 19 and dict(actual, plan=prior["plan"]) == prior,
            "numerical or identity drift",
        )
        info.update(
            fields=19,
            platform=platform,
            plan_difference="code commit only",
            original_plan=prior["plan"],
            integrated_plan=actual["plan"],
        )
    return info


if __name__ == "__main__":
    print(
        json.dumps(install(Path(sys.argv[1]), Path(sys.argv[2]), True, *sys.argv[3:]))
    )
