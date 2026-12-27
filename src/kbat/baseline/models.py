"""Register sealed production artifacts and export them through kbat.model/1."""

from pathlib import Path
from .. import handoff
from ..common import check, read, digest, sha
from .core import (
    cfg,
    profile,
    snapshot,
    asset,
    recipe,
    MODELS,
    METHODS,
    destination,
    integrity,
)


def sealed(model, method, run):
    check(
        model in MODELS
        and method in ("initial", *METHODS)
        and run == cfg(model)["run"],
        "unregistered model/run",
    )
    base = method == "initial"
    path = asset(
        model + ("/evidence/B0.json" if base else "/" + method + "/model.json")
    )
    doc = read(path)
    check(doc["provenance_sha"] == handoff.provenance(doc), "original manifest")
    updates = 0
    if not base:
        c = recipe(model, method)[0]
        check(
            doc["method_id"] == c["method_id"]
            and doc["config_sha"] == digest(c)
            and doc["steps"] == 64
            and doc["code"] == cfg("data.lock")["models"][model]["code"],
            "production checkpoint",
        )
        end = read(asset(model + "/" + method + "/chain.json"))[-1]["commit"]
        check(end["step"] == 64, "checkpoint step")
        updates = end["updates"]
    return path, doc, bind(model, method, run, updates, sha(path))


def bind(model, method, run, updates, original=None):
    return dict(
        model=model,
        method=method,
        run=run,
        original=original,
        updates=updates,
        consumed=0 if method == "initial" else 64,
        manifest=cfg("data.lock")["manifest"],
        recipe=None if method == "initial" else digest(recipe(model, method)[0]),
        implementation=integrity(),
    )


def resolve(path, doc, full=False):
    b = doc["baseline"]
    m = b["model"]
    method = b["method"]
    check(m in MODELS and method in (*METHODS, "initial"), "model/method")
    base, tok, tpl = profile(m)
    check(
        (doc["base"], doc["tokenizer"], doc["template"]) == (base, tok, tpl)
        and doc["schema"] == handoff.SCHEMA
        and doc["provenance_sha"] == handoff.provenance(doc),
        "model identity",
    )
    adapter = None
    if b["original"]:
        orig, known, binding = sealed(m, method, b["run"])
        check(
            b == binding
            and all(doc[k] == v for k, v in known.items() if k != "adapter"),
            "sealed identity",
        )
    else:
        check(method != "initial" and b["run"] != cfg(m)["run"], "reserved run")
        folder = destination(m, method, b["run"])
        committed = read(folder / "commit-064.json")
        check(
            b == bind(m, method, b["run"], committed["updates"])
            and committed["step"] == 64
            and committed["version"] == read(folder / "step-064.json")["post_version"]
            and sha(folder / "step-064.json") == committed["row"],
            "uncommitted adapter",
        )
        check(
            doc["method_id"] == recipe(m, method)[0]["method_id"]
            and doc["steps"] == 64
            and doc["config_sha"] == b["recipe"]
            and doc["run_id"] == b["run"]
            and doc["files"] == read(folder / "final-files.json"),
            "training identity",
        )
    if method == "initial":
        check(
            doc["kind"] == "base" and doc["files"] is doc["adapter"] is None,
            "B0 fields",
        )
    else:
        check(
            doc["kind"] == "lora"
            and doc["adapter"]
            and not Path(doc["adapter"]).is_absolute(),
            "expected relative adapter",
        )
        adapter = (path.parent / doc["adapter"]).resolve()
        check(
            {k: handoff.actual(adapter / k) for k in (handoff.CONFIG, handoff.WEIGHT)}
            == doc["files"],
            "adapter digest",
        )
        handoff.check_adapter(adapter, base=base, fixed=True)
    check(
        doc["weight_id"] == digest(dict(base=base, adapter=doc["files"])), "weight ID"
    )
    return dict(
        **doc,
        base_path=str(snapshot(m, full)),
        adapter_path=str(adapter) if adapter else None
    )


def consume(path, full=True):
    path = Path(path).absolute()
    return resolve(path, read(path), full)


def export(model, method, run, out):
    orig, doc, b = sealed(model, method, run)
    out = Path(out).absolute()
    from .core import private

    check(
        out.resolve() == out
        and not any(
            out.is_relative_to(private() / d)
            for d in ("data", "models", "third_party", "runs/research", "cache")
        ),
        "protected destination",
    )
    if out.exists():
        check(consume(out, False)["baseline"] == b, "export conflict")
    else:
        handoff.export(
            out,
            adapter=orig.parent if doc["files"] else None,
            profile=profile(model),
            binding=b,
            **{
                k: doc[k]
                for k in (
                    "source",
                    "display",
                    "run_id",
                    "method_id",
                    "config_sha",
                    "steps",
                    "code",
                )
            }
        )
    return dict(path=str(out), manifest_sha=sha(out), weight_id=doc["weight_id"], **b)
