"""Local navigation only. Never use a navigation link as a trusted restore source."""

import argparse, csv, io, os, subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research import layout, journal as j
from src.kbat.common import ROOT, check, digest


def link_plan(repo, assets):
    repo, assets = map(j.direct, (repo, assets))
    check(
        repo.is_dir()
        and not repo.is_relative_to(assets)
        and not assets.is_relative_to(repo),
        "overlapping paths",
    )
    pairs = {
        repo / k: j.direct(assets / "views" / k) for k in ("ckpt", "logs", "results")
    }
    for path, target in pairs.items():
        check(
            subprocess.run(
                ["git", "-C", repo, "check-ignore", "-q", "--", path.name]
            ).returncode
            == 0,
            "ignored link required: " + path.name,
        )
        check(
            not subprocess.check_output(
                ["git", "-C", repo, "ls-files", "--", path.name]
            ),
            "tracked view path",
        )
        check(
            not os.path.lexists(path)
            or (path.is_symlink() and os.readlink(path) == str(target)),
            "existing entry " + str(path),
        )
        check(not target.exists() or target.is_dir(), "not a directory")
    return pairs


def init(repo, assets):
    pairs = link_plan(repo, assets)
    for path, target in pairs.items():
        target.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not os.path.lexists(path):
            path.symlink_to(target, target_is_directory=True)


def native(vault, key, *, training=False):
    check(j.pointer(vault) == j.h(key), "use the trusted VERIFIED point")
    files = {}
    top = j.loadpoint(vault, key)
    identity = top["identity"]
    check(
        (
            top["phase"] == "archived"
            or training
            and top["phase"] in ("trained", "evaluation")
        )
        and identity["scope"] == "formal"
        and not top["inflight"],
        "formal archive only",
    )
    for k in j.chain(vault, key):
        m = j.loadpoint(vault, k)
        check(m["identity"] == identity, "mixed archive identity")
        files.update(
            {k: v for k, v in m["files"].items() if j.needed(identity, k, top["batch"])}
        )
    return identity, files


def mapping(vault, files):
    for k, (h, size) in sorted(files.items()):
        j.pathkey(k)
        p = j.file(j.obj(vault, j.h(h)))
        check(p.stat().st_size == size, "missing archive content")
        yield k, p, h, size


def expose(assets, vault, key, label, *, automatic=False):
    j.h(key)
    assets, vault = map(j.direct, (assets, vault))
    check(
        not assets.is_relative_to(vault)
        and not (assets / "views").is_relative_to(vault)
        and not vault.is_relative_to(assets / "views"),
        "view inside archive",
    )
    if (vault / "indexes" / key).exists():
        from research import unified_archive as archive

        check(j.pointer(vault) == j.h(key), "unverified index")
        doc = j.parse(j.raw(vault / "indexes" / key, 64 << 20))
        i = doc["manifest"]["identity"]
        archive.validate(
            dict(**doc["scope"], run=i["run_id"], identity=digest([doc["scope"], i])),
            doc,
            key,
        )
        phase = doc["phase"]
        check(
            phase == "archived" or automatic and phase == "trained",
            "incomplete archive",
        )
        run, method, model = i["run_id"], i["method"], "qwen3-4b"
        files = {k: [h, doc["sizes"][h]] for k, h in doc["files"].items()}

        def entries():
            for k, (h, n) in sorted(files.items()):
                p = j.file(j.obj(vault, j.h(h)))
                check(p.stat().st_size == n, "incomplete archive")
                yield k, p, h, n

        rows = entries()
        from src.kbat.unified import epochs

        end = epochs.total(i)
        final = epochs.model_dir(end) + "/"
        state = f"step-{end:03}/state.pt"
    else:
        i, files = native(vault, key, training=automatic)
        phase = j.loadpoint(vault, key)["phase"]
        run, method, model = i["run"], i["method"], i["model"]
        rows = mapping(vault, files)
        final = "train/final/"
        state = f"train/state-{i['total']:03}.pt"
    if automatic:
        rel = relative(i, doc["scope"] if "run_id" in i else i)
    else:
        rel = Path(j.name(model), j.name(method), j.name(label) + "-" + j.name(run))
    links = {}
    out = io.StringIO()
    answers = io.StringIO()
    answer_writer = csv.writer(answers)
    answer_writer.writerow(["step", "logical_name", "local_object", "sha256", "bytes"])
    w = csv.writer(out)
    w.writerow(["logical_name", "local_object", "sha256", "bytes"])
    check(
        state in files and final + "adapter_model.safetensors" in files,
        "missing final model",
    )
    for k, p, h, n in rows:
        w.writerow([k, p, h, n])
        parts = Path(k).parts
        if (
            "online" in parts
            and len(Path(k).stem) == 64
            and k.endswith(".json")
            and parts[-2].startswith("step-")
        ):
            answer_writer.writerow([int(parts[-2][5:]), k, p, h, n])
        if (
            k.startswith("online/step-")
            and parts[-1]
            in ("adapter_model.safetensors", "adapter_config.json", "model.json")
            and "/".join(parts[:-1]) + "/model.json" in files
        ):
            step = int(parts[-2][5:]) - 1
            links[
                assets
                / "views/ckpt"
                / rel
                / f"epoch-{step//epochs.BATCHES:03}"
                / parts[-1]
            ] = p
        if automatic and k.startswith("step-") and k.endswith("/commit.json"):
            links[assets / "views/results" / rel / "updates" / (parts[0] + ".json")] = p
        if k.startswith(("train/step-", "diagnostics-")):
            links[assets / "views/logs" / rel / "loss" / Path(k).name] = p
        if (
            k == state
            or k.startswith(final)
            and k.split("/")[-1]
            in ("model.json", "adapter_config.json", "adapter_model.safetensors")
        ):
            cat, filename = "ckpt", "final/" + Path(k).name
        elif k.startswith("log/"):
            cat, filename = "logs", k[4:]
        elif (
            k.startswith(
                (
                    "results/",
                    "evaluation/",
                    "train/step-",
                    "train/graded-",
                    "train/plan.json",
                    "train/extra-",
                    "train/commit-",
                    "train/bound-",
                    "train/experiment_config_diff.md",
                )
            )
            or "/" not in k
        ):
            cat, filename = "results", k
        else:
            continue
        dst = assets / "views" / cat / rel / filename
        check(dst not in links, "duplicate alias")
        links[dst] = p
    # The CSV maps individual responses without tens of thousands of symlinks.
    index = assets / "views/results" / rel / "objects.csv"
    info = assets / "views/logs" / rel / "identity.json"
    if automatic and phase == "archived":
        index = index.with_name("objects-archived.csv")
        info = info.with_name("identity-archived.json")
    records = {
        index: out.getvalue().encode(),
        index.with_name("answers.csv"): answers.getvalue().encode(),
        info: j.encode(dict(point=key, identity=i, archive=str(vault))),
    }
    if automatic and "run_id" in i:
        # Reuse the verified CPU checkpoint, never instantiate a model.
        import torch

        pkt = torch.load(
            j.file(j.obj(vault, files[state][0])),
            weights_only=True,
            mmap=True,
            map_location="cpu",
        )
        check(
            pkt["identity"] == i and len(pkt["history"]) == end,
            "wrong training history",
        )
        records[info.with_name("history.json")] = j.encode(pkt["history"])
    for cat in ("ckpt", "logs", "results"):
        target = assets / "views" / cat / rel
        if not automatic:
            links[target.parent / label] = target
    for path, source in links.items():
        j.direct(path.parent)
        check(
            not os.path.lexists(path)
            or path.is_symlink()
            and os.readlink(path) == str(source),
            "conflicting link",
        )
    for path, data in records.items():
        j.direct(path)
        check(
            not os.path.lexists(path) or j.file(path).read_bytes() == data,
            "index conflict",
        )
    check(j.pointer(vault) == key, "HEAD changed")
    for path, source in links.items():
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not os.path.lexists(path):
            path.symlink_to(source)
    for path, data in records.items():
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not path.exists():
            with path.open("xb") as f:
                f.write(data)
    return rel


def relative(ident, scope):
    return Path(
        j.name(ident.get("model", "qwen3-4b")),
        j.name(ident["method"]),
        j.name(ident.get("run_id") or ident["run"]),
        j.name(scope["instance"]),
        j.name(scope["generation"]),
    )


def live(assets, vault, ident, scope, logs):
    """Generation-specific links. Never replace an existing user entry."""
    rel = relative(ident, scope)
    for section in ("ckpt", "logs", "results"):
        target = j.mkdir(assets / "views" / section / rel)
        names = {"VERIFIED": vault / "VERIFIED"}
        if section == "logs":
            names["training"] = logs
            if logs.name == "files" and logs.parent == vault / "training-logs":
                names["training-index.json"] = logs.parent / "index.json"
        if section == "results":
            names["backup-status.json"] = vault / "status"
        for name, src in names.items():
            src = j.direct(src)
            dst = target / name
            if not os.path.lexists(dst):
                dst.symlink_to(src)
            check(dst.is_symlink() and os.readlink(dst) == str(src), "view conflict")
    return rel


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path)
    p.add_argument("--vault", type=Path)
    p.add_argument("--point")
    p.add_argument("--label")
    p.add_argument("--init", action="store_true")
    a = p.parse_args()
    base = layout.base(root=a.assets)
    if a.init:
        link_plan(ROOT, base)
    if a.vault or a.point or a.label:
        check(a.vault and a.label and a.point, "vault, point and label required")
        print(expose(base, a.vault, j.h(a.point), a.label))
    if a.init:
        init(ROOT, base)
    print(base / "views")


if __name__ == "__main__":
    os.umask(0o077)
    main()
