"""The sole train-to-eval file contract. No ML runtime imports."""

import os, re, struct
from .common import ROOT, Path, sha, digest, read, write, check, commit, json, lru_cache

BASE = read(ROOT / "configs/base.json")
SCHEMA = "kbat.model/1"
WEIGHT = "adapter_model.safetensors"
CONFIG = "adapter_config.json"
TOKENIZER = BASE["files"]["tokenizer.json"]
TEMPLATE = BASE["files"]["tokenizer_config.json"]


def snapshot():
    return Path(read(ROOT / "models/location.json")["snapshot"])


@lru_cache(maxsize=32)
def hashed(path, inode, size, mtime, ctime):
    return sha(path)


def actual(path):
    check(path.is_file(), "missing required file " + path.name)
    s = path.stat()
    return hashed(path.resolve(), s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def validate_base(tokenizer_only=False):
    p = snapshot()
    check(p.is_absolute() and p.name == BASE["revision"], "base revision")
    for k, v in BASE["files"].items():
        if tokenizer_only and k.endswith(".safetensors"):
            continue
        check(actual(p / k) == v, "base digest " + k)
    return p


def check_adapter(p, *, base=BASE, fixed=False):
    gemma = "language_map" in base
    c = read(p / CONFIG)
    check(
        c.get("peft_type") == "LORA"
        and (
            c.get("base_model_name_or_path") == base["id"]
            or (
                gemma
                and Path(c.get("base_model_name_or_path", "")).name == base["revision"]
            )
            or Path(c.get("base_model_name_or_path", "")).parts[-3:]
            == (
                "models--" + base["id"].replace("/", "--"),
                "snapshots",
                base["revision"],
            )
        )
        and c.get("revision") in (None, base["revision"]),
        "adapter/base incompatible",
    )
    rank = c["r"]
    check(
        type(rank) == int
        and 0 < rank <= 64
        and c["lora_alpha"] > 0
        and not c.get("use_dora"),
        "adapter rank or type",
    )
    with open(p / WEIGHT, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        check(0 < n < 16000000, "adapter header")
        hdr = json.loads(f.read(n))
        size = os.fstat(f.fileno()).st_size - 8 - n
    hdr.pop("__metadata__", None)
    dims = dict(
        q_proj=(2560, 4096),
        k_proj=(2560, 1024),
        v_proj=(2560, 1024),
        o_proj=(4096, 2560),
        gate_proj=(2560, 9728),
        up_proj=(2560, 9728),
        down_proj=(9728, 2560),
    )
    if gemma:
        dims.update(
            q_proj=(2560, 2048),
            o_proj=(2048, 2560),
            gate_proj=(2560, 10240),
            up_proj=(2560, 10240),
            down_proj=(10240, 2560),
        )
    layers = 34 if gemma else 36
    if fixed:
        check(
            len(hdr) == layers * 14
            and rank == 64
            and c["lora_alpha"] == 128
            and set(c["target_modules"]) == set(dims),
            "fixed LoRA",
        )
    offsets = []
    for name, h in hdr.items():
        match = re.fullmatch(
            r"base_model\.model\.model\.layers\.(\d+)\.(self_attn|mlp)\.(\w+)\.lora_([AB])\.weight",
            name,
        )
        check(
            match
            and int(match[1]) < layers
            and match[3] in c["target_modules"]
            and match[3] in dims,
            "adapter target",
        )
        a, b = dims[match[3]]
        shape = [rank, a] if match[4] == "A" else [b, rank]
        start, end = h["data_offsets"]
        check(
            h["shape"] == shape
            and end - start
            == shape[0] * shape[1] * {"F32": 4, "BF16": 2, "F16": 2}[h["dtype"]],
            "adapter dimensions",
        )
        check(
            name.replace(
                "lora_" + match[4], "lora_" + ("A" if match[4] == "B" else "B")
            )
            in hdr,
            "adapter pair",
        )
        offsets.append((start, end))
    cursor = 0
    for start, end in sorted(offsets):
        check(start == cursor, "adapter offset")
        cursor = end
    check(cursor == size > 0, "adapter size")


def identity(files):
    return digest(dict(base=BASE, adapter=files))


def export(
    path,
    *,
    adapter,
    run_id,
    method_id,
    steps,
    config_sha,
    source,
    code=None,
    display=None,
    profile=None,
    binding=None
):
    path = Path(path).absolute()
    files = (
        None if adapter is None else {k: actual(adapter / k) for k in (CONFIG, WEIGHT)}
    )
    base, tok, template = profile or (BASE, TOKENIZER, TEMPLATE)
    doc = dict(
        schema=SCHEMA,
        kind="base" if adapter is None else "lora",
        base=base,
        tokenizer=tok,
        template=template,
        run_id=run_id,
        method_id=method_id,
        display=display or method_id,
        steps=steps,
        config_sha=config_sha,
        source=source,
        code=code or commit(),
        adapter=os.path.relpath(adapter, path.parent) if adapter else None,
        files=files,
        weight_id=digest(dict(base=base, adapter=files)),
    )
    doc["provenance_sha"] = provenance(doc)
    if profile is None:
        resolve(path, doc)
    else:
        from .baseline.models import resolve as validate

        doc["baseline"] = binding
        validate(path, doc)
    write(path, doc, exclusive=True)
    return dict(path=str(path), manifest_sha=sha(path), **doc)


def provenance(doc):
    return digest(
        {
            k: doc[k]
            for k in (
                "schema",
                "run_id",
                "method_id",
                "code",
                "source",
                "steps",
                "config_sha",
                "weight_id",
            )
        }
    )


def resolve(path, doc, expected=None, *, metadata_only=False):
    check(doc.get("schema") == SCHEMA, "unsupported schema")
    check(
        doc.get("base") == BASE
        and doc.get("tokenizer") == TOKENIZER
        and doc.get("template") == TEMPLATE,
        "base/tokenizer/template incompatible",
    )
    for k in ("run_id", "method_id", "source", "code", "display"):
        check(isinstance(doc.get(k), str) and doc[k].strip(), k)
    check(re.fullmatch("[a-f0-9]{40}|[a-f0-9]{64}", doc["code"]), "code version")
    kind = doc.get("kind")
    check(kind in ("base", "lora"), "unknown kind")
    a = None
    if kind == "lora":
        check(
            type(doc.get("steps")) == int
            and doc["steps"] >= 0
            and re.fullmatch("[a-f0-9]{64}", doc.get("config_sha") or ""),
            "steps/config_sha",
        )
        check(
            doc.get("adapter") and not Path(doc["adapter"]).is_absolute(),
            "missing relative adapter",
        )
        a = (path.parent / doc["adapter"]).resolve()
        files = (
            {k: actual(a / k) for k in (CONFIG, WEIGHT)}
            if not metadata_only
            else {CONFIG: actual(a / CONFIG), WEIGHT: doc["files"][WEIGHT]}
        )
        check(files == doc.get("files"), "adapter digest mismatch")
        check_adapter(a)
    else:
        check(
            all(doc[k] is None for k in ("adapter", "files", "config_sha", "steps")),
            "base fields",
        )
    check(identity(doc["files"]) == doc.get("weight_id"), "weight_id")
    check(provenance(doc) == doc.get("provenance_sha"), "training provenance mismatch")
    if doc["source"] in ("verified-zero500-v1/formal400", "phase2/full_solution_opsd"):
        matches = [
            v
            for v in read(ROOT / "configs/baselines.json").values()
            if v["run_id"] == doc["run_id"]
        ]
        check(
            len(matches) == 1 and all(doc[k] == v for k, v in matches[0].items()),
            "sealed baseline mismatch",
        )
    if expected is not None:
        for k, v in expected.items():
            check(doc[k] == v, "baseline mismatch " + k)
    return dict(
        base_path=str(snapshot() if metadata_only else validate_base()),
        adapter_path=str(a) if a else None,
        **doc
    )


def consume(path, expected=None, *, metadata_only=False):
    path = Path(path).absolute()
    raw = path.read_bytes()
    return dict(
        manifest_sha=digest(raw),
        **resolve(path, json.loads(raw), expected, metadata_only=metadata_only)
    )
