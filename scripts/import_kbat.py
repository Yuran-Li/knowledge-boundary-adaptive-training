"""Offline one-way importer. Historical sources are explicit, never importable."""

import sys, argparse, shutil, tempfile, subprocess, os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.kbat.common import ROOT, read, sha, digest, write, check, lines, local, js
from src.kbat.handoff import BASE, CONFIG, WEIGHT, check_adapter, identity


def seal(root, complete):
    p = root / "CHECKSUMS.sha256"
    check(sha(p) == read(complete)["checksums_sha256"], "archive seal")
    return {k: v for v, k in (s.strip().split("  ", 1) for s in p.open())}


def publish(root, rel, build):
    dest = local(root, rel)
    subprocess.run(
        ["git", "-C", root, "check-ignore", "-q", str(dest / "probe")], check=True
    )
    check(
        not subprocess.check_output(["git", "-C", root, "ls-files", rel]),
        "tracked private files",
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=dest.parent, prefix=".import-"))
    build(stage)

    def inventory(p):
        return {
            str(x.relative_to(p)): sha(local(p, x.relative_to(p)))
            for x in sorted(p.rglob("*"))
            if x.is_file()
        }

    files = inventory(stage)
    if dest.exists():
        check(files == inventory(dest), "version conflict, retained " + str(stage))
        shutil.rmtree(stage)
    else:
        stage.rename(dest)
    print(rel, digest(files), flush=True)


def copy(src, dst, value):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    check(sha(dst) == value, "source digest " + src.name)


def training(a):
    f = a.formal
    seals = seal(f, f.parent / "COMPLETE.json")

    def source(path):
        check(sha(f / path) == seals[path], "archive " + path)
        return f / path

    for k, v in read(source("training/plans.json")).items():
        check(sha(source(k)) == v, "plans")
    verified = list(lines(source("verified400.jsonl")))
    rows = list(lines(source("train_whitelist.jsonl")))
    batches = read(source("training/batches.json"))
    refs = read(source("training/inputs.json"))
    check(
        len(verified) == len(rows) == len(refs) == len({r["id"] for r in rows}) == 400
        and len(batches) == 100,
        "roster",
    )
    for x, y, z in zip(verified, rows, refs, strict=True):
        check(
            all(x[k] == v for k, v in y.items())
            and x["id"] == z["id"]
            and digest(x["verified_solution"].encode()) == z["expert"]
            and digest(x["problem"].encode()) == z["problem"],
            "solution or prompt",
        )

    def freeze(p):
        for old, new in [
            ("train_whitelist.jsonl", "train.jsonl"),
            ("training/batches.json", "order.json"),
        ]:
            copy(source(old), p / new, seals[old])
        write(
            p / "answers.jsonl",
            "".join(
                js({k: x[k] for k in ("id", "verified_gold", "aliases")}) + "\n"
                for x in verified
            ),
        )
        write(
            p / "manifest.json",
            dict(
                dataset="verified_zero_400/v1",
                source="verified-zero500-v1/formal400",
                verified=seals["verified400.jsonl"],
                plan=seals["training/plans.json"],
                files={x.name: sha(x) for x in p.iterdir()},
            ),
        )
        print("manifest", sha(p / "manifest.json"))

    def models(p):
        binding = read(source("evaluation/binding.json"))["models"]
        check(
            binding == read(source("VALIDATION.json"))["models"],
            "evaluation model loading",
        )
        check(a.base.resolve().name == BASE["revision"], "revision")
        for k, v in BASE["files"].items():
            check(sha(a.base / k) == v, "base digest " + k)
        receipts = {}
        for arm in binding:
            info = binding[arm]
            check(info["revision"] == BASE["revision"], "revision")
            files = None
            if arm != "B0":
                report = read(source("validation/" + arm + ".json"))
                d = "training/" + arm + "/"
                files = report["files"]
                check(
                    report["updates"] == 100
                    and report["sha256"] == info["model_key"]
                    and report["terminal"] == sha(source(d + "terminal.json")),
                    "terminal",
                )
                check(
                    Path(info["adapter"]).name == "checkpoint-100"
                    and Path(info["adapter"]).parent.name == arm,
                    "loaded adapter",
                )
                for k, v in files.items():
                    copy(source(d + "checkpoint-100/" + k), p / arm / k, v)
                check_adapter(p / arm)
                prev = report["initial"]
                total = online = 0
                for i, b in enumerate(batches, 1):
                    s = source(d + f"step-{i:03}.json")
                    r = read(s)
                    c = read(source(d + f"commit-{i:03}.json"))
                    check(
                        c["step_sha"] == sha(s)
                        and r["step"] == c["step"] == i
                        and r["before"] == prev
                        and r["after"] == c["version"]
                        and r["denom"] == 8,
                        "commit chain",
                    )
                    check(
                        [t["id"] for t in r["records"]] == b["ids"]
                        and r["lr"] == read(f / d / "config.json")["lr"],
                        "order/lr",
                    )
                    for t, j in zip(r["records"], b["index"], strict=True):
                        z = refs[j]
                        check(
                            t["expert"] == z["expert"]
                            and t["prompt"] == z["prompt"]
                            and t["context"]
                            == z["teacher" if arm == "B1" else "target"],
                            "input digest",
                        )
                    total += r["effective"]
                    online += r["online"]
                    prev = r["after"]
                check(
                    prev == report["final"]
                    and total == report["effective_tokens"]
                    and online == report["rollouts"],
                    "ledger",
                )
                copy(
                    source(d + "config.json"),
                    p / arm / "recipe.json",
                    seals[d + "config.json"],
                )
                write(p / arm / "receipt.json", report)
            receipts[arm] = dict(
                model_key=info["model_key"],
                files=files,
                weight_id=identity(files),
                config_sha=seals.get("training/" + arm + "/config.json"),
                steps=None if not files else 100,
            )
        write(p / "mapping.json", receipts)
        copy(
            source("training/inputs.json"),
            p / "inputs.json",
            seals["training/inputs.json"],
        )
        copy(
            source("training/batches.json"),
            p / "batches.json",
            seals["training/batches.json"],
        )
        for k in [
            "engineering/002/code.json",
            "training/d49ac9a520eb3c7b143b1078083b823233e447ed6203f0a4060b43f79ab85d0a.json",
        ]:
            for key, v in read(source(k)).items():
                if key.startswith("code/") and key != "code/fast_eval.py":
                    check(sha(source(key)) == v, "source version " + key)
        write(
            p / "versions.json",
            dict(
                repo=read(source("inputs.json"))["commit"],
                single=seals[k],
                parallel=seals["engineering/002/code.json"],
                binding=seals["evaluation/binding.json"],
            ),
        )

    publish(a.dest, "data/train/verified_zero_400/v1", freeze)
    a.dest.joinpath("models").mkdir(exist_ok=True)
    loc = a.dest / "models/location.json"
    if loc.exists():
        check(read(loc)["snapshot"] == str(a.base.resolve()), "location conflict")
    else:
        write(loc, dict(snapshot=str(a.base.resolve())), True)
    publish(a.dest, "models/formal400", models)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices=["training", "benchmarks", "formal", "math", "omni", "dependencies"],
    )
    parser.add_argument("--dest", type=Path, default=ROOT)
    for field in ("base", "formal", "external", "math", "omni", "verifier"):
        parser.add_argument("--" + field, type=Path)
    a = parser.parse_args()
    a.dest = a.dest.resolve()
    if a.stage == "training":
        training(a)
    else:
        sys.path.insert(0, str(ROOT / "scripts"))
        from import_eval import migrate

        migrate(a, publish, seal, copy)
