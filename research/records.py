"""Portable experiment evidence and append-only offline interchange."""

import csv, json, os, shutil, re, itertools, uuid, datetime, hashlib, tempfile
from pathlib import Path
from src.kbat.common import check, read, sha, digest, write, ROOT
from src.kbat.baseline import core
from src.kbat.baseline.protocol_guard import verify
from src.kbat.router_b import POLICIES, VERSION

CFG = ROOT / "configs/research"
METHODS = read(CFG / "methods.json")
PLATFORMS = read(CFG / "platforms.json")
UNKNOWN = "UNKNOWN"
ISD = "qwen1024-isdpo-bikl-g8-8k-level1-v1"
ARM = "I-SDPO-1024"  # Private ABI in separate, sealed execution trees.
ISD_METHODS = ("isdpo", "isdpo-kbat")


def verify_bindings():
    from src.kbat import router_b
    from src.kbat.baseline import protocol_guard
    from . import bindings

    bindings.check_files(ROOT)
    for mod in (router_b, protocol_guard):
        check(
            Path(mod.__file__).resolve()
            == ROOT.joinpath(*mod.__name__.split(".")).with_suffix(".py"),
            "wrong module origin",
        )
    for key in os.environ:
        if re.match(
            r"^(KBAT_|ISDPO_)?(GRPO($|_)|REWARD($|_)|TRAIN_REWARD$|ROUTER($|_)|ROUTING$|KL_COEF|REFERENCE($|_)|MATH_VERIFY|DUAL_CLIP|STD_NORMALIZATION|ADVANTAGE|GR[PO]+_RECIPE)",
            key,
        ):
            raise ValueError("frozen environment override: " + key)
    for k in (
        "KBAT_KL_DIRECTION",
        "KBAT_KL_CAP",
        "KBAT_METHOD_ID",
        "KBAT_METHOD",
        "KBAT_MIXED",
        "KBAT_SCORER",
        "KBAT_GROUP_SIZE",
        "KBAT_ADVANTAGE",
        "KBAT_RATIO_CLIP",
        "KBAT_LOW_VAR_KL",
        "KBAT_B0",
        "KBAT_STD_CORRECTION",
    ):
        check(k not in os.environ, "frozen environment override: " + k)
    check(int(os.getenv("KBAT_CHUNK", "128")) > 0, "invalid chunk")


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def ident(server):
    return server + "-" + uuid.uuid4().hex


def valid(v):
    check(
        isinstance(v, str) and re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]{0,78}", v),
        "unsafe identifier",
    )
    return v


def config(model, method, suite, platform):
    check(
        method in METHODS and suite in core.SUITES and platform in PLATFORMS,
        "unknown method/profile",
    )
    verify_bindings()
    for file in ("methods", "platforms", "isdpo", "isdpo-kbat"):
        name = "configs/research/" + file + ".json"
        check(
            sha(ROOT / name) == read(CFG / "compatibility.json")["pins"][name],
            "unreviewed recipe or profile: " + file,
        )
    info = core.cfg(model)
    meta = METHODS[method]
    check(model in PLATFORMS[platform]["models"], "Gemma cloud BLOCKED")
    check(
        meta["router"] == VERSION and meta["recipe"] == method,
        "unregistered method recipe",
    )
    fp = verify(model)
    if meta["adapter"] == "isdpo":
        check(model == core.Q and suite == "level1", "I-SDPO requires Qwen Level 1")
        c = core.cfg("common") | info["train"] | read(CFG / "isdpo.json")
        check(
            digest(c)
            == "39d1c97d1078df35884dce798de72749e11baa062d170ce4648bc1b861acb26e",
            "I-SDPO frozen plan",
        )
        if method == "isdpo-kbat":
            matched = c | read(CFG / "isdpo-kbat.json")
            check(
                matched
                == dict(
                    c,
                    method_id="qwen1024-isdpo-kbat-v2/I-SDPO-KBAT-1024",
                    grpo=core.cfg("common")["grpo"],
                ),
                "unexpected matched recipe delta",
            )
            c = matched
        from src.kbat.baseline.loader import dataset

        _, ordered, _ = dataset(c)
        order = digest(ordered)
        check(
            order == "df2849f0818ddfec4925452d6d9a8940dfbb86e09e5930840d3f3045bde720ee",
            "I-SDPO sample order",
        )
    else:
        check(meta["adapter"] == "baseline", "unknown adapter")
        c = core.recipe(model, method)[0]
        old = read(core.asset(model + "/" + method + "/plan.json"))
        check(
            old["config"] == c and old["config_sha"] == digest(c),
            "historical plan mismatch",
        )
        order = old["order_sha"]
    check(
        c["arm"].removeprefix("Gemma-") == meta["policy"] + "-1024"
        and c["route"] == "B"
        and c["G_route"] == 8
        and c["steps"] == 64
        and c["epochs"] == 1
        and c["batch"] == 16
        and c["train_devices"] == c["sample_devices"] == 4,
        "frozen topology or recipe",
    )
    zero, direction, adv = POLICIES[meta["policy"]]
    check(
        (direction.lower() or "none") == c["kl_direction"]
        or (direction == "BiKL" and method in ISD_METHODS),
        "wrong KL definition",
    )
    if method == "isdpo-kbat":
        adv = POLICIES["GRPO-only"][2]
    check(
        meta["mixed"] == ("isdpo-original-v1" if method == "isdpo" else "kbat-grpo-v1"),
        "mixed binding mismatch",
    )
    _, tok, tpl = core.profile(model)
    return dict(
        model=model,
        method=method,
        model_config=info,
        execution_runtime=(
            "restored I-SDPO backend"
            if method in ISD_METHODS
            else PLATFORMS[platform]["runtime"]
        ),
        recipe=c,
        scientific_id=digest([model, method, c, fp, meta["mixed"], order]),
        components=meta | dict(zero=zero, advantage=adv),
        order=order,
        tokenizer=tok,
        template=tpl,
        scorer=info["reward"],
        guard=fp,
        evaluation=dict(
            suite=suite,
            protocol=core.cfg(suite),
            engine=info["eval"],
            versions=read(ROOT / "configs/eval/dependencies.json"),
        ),
        platform=PLATFORMS[platform],
        seed=c["seed"],
        budget=dict(
            epochs=1,
            prompts=1024,
            batches=64,
            max_updates=64,
            slots=8192,
            shared_first=128 if method in ISD_METHODS else 0,
            answers_per_update=128,
            microbatch=1,
            nominal_per_rank=32,
        ),
    )


def axes(plan, meta, ev, rule, tokenizer, template):
    c = plan["config"]
    alg = "arm method_id G_distill guidance grpo cap loss_k kl_direction ema_new entropy_beta is_max sdpo_lambda".split()
    method = {
        k: c[k]
        for k in alg
        if k in c and k not in ["arm", "method_id", "ema_new", "guidance"]
    }
    return dict(
        model=plan["base"],
        initial=c["initial"],
        behavior=c["behavior"],
        tokenizer=tokenizer,
        template=template,
        dataset=c["dataset"],
        split=c["manifest_sha"],
        order=plan["order_sha"],
        batch=c["batch"],
        group=c["G_route"],
        epoch=c["epochs"],
        sampling=c["sampling"],
        generation=[plan["online"], c["context"], c["rollout_seed"]],
        optimizer=[
            c[k]
            for k in (
                "optimizer",
                "lr",
                "weight_decay",
                "eps",
                "adamw_betas",
                "clip_norm",
            )
        ],
        scheduler=[c["schedule"], c["steps"]],
        seed=c["seed"],
        lora=c["lora"],
        reward=rule,
        router=c["route"],
        topology=[c["train_devices"], c["sample_devices"], c["microbatch"]],
        method=meta["policy"],
        teacher=[
            meta["teacher"],
            c["guidance"],
            c["teacher_limit"],
            c["wrapper"],
            c.get("ema_new", "N/A"),
        ],
        loss=method,
        precision=c["precision"],
        evaluation=ev,
        remaining={
            k: v
            for k, v in c.items()
            if k
            not in alg
            + "initial dataset manifest_sha batch G_route epochs sampling context rollout_seed optimizer lr weight_decay eps adamw_betas clip_norm schedule steps seed lora route train_devices sample_devices microbatch teacher_limit wrapper precision behavior".split()
        },
    )


def protocol(a):
    return digest(
        {
            k: v
            for k, v in a.items()
            if k not in ("method", "teacher", "loss", "evaluation")
        }
    )


def history(lab, include_isdpo=True):
    # Only evidence produced by that run. Never fill holes from today's configs.
    folders = (
        [lab / "runs/research" / ISD]
        if include_isdpo and (lab / "runs/research" / ISD / "protocol.json").exists()
        else []
    )
    folders += sorted(
        (lab / "runs/research").glob("*-native-minimal-b-g8-8k-level1-v1")
    )
    check(folders, "no historical project receipts under --assets")
    for x in folders:
        p = read(x / "protocol.json")
        s = read(x / "STATUS.json")
        pf = read(x / "PREFLIGHT.json")
        cards = list(pf.get("driver", {}).values())
        for arm, config0 in p["training"].items():
            name = arm.removeprefix("Gemma-").removesuffix("-1024")
            m = {"GRPO-only": "grpo", "M1": "m1", "M1-F": "m1-f", "I-SDPO": "isdpo"}[
                name
            ]
            model = core.G if arm.startswith("Gemma-") else core.Q
            d = x / "worktree/runs/train" / (x.name + "-" + arm)
            plan = read(d / "plan.json")
            check(
                plan["config"] == config0
                and digest(config0) == plan["config_sha"]
                and p["commit"] == plan["code"],
                "historical conflict",
            )
            commits = sorted(d.glob("commit-???.json"))
            last = read(commits[-1])
            check(
                last["step"] == len(commits) and last["plan"] == digest(plan),
                "unsigned progress",
            )
            rule = digest(read(x / "reward_pin.json"))
            check(
                p["scorers"]["reward_fp"] == rule
                and p["scorers"]["routing"] == config0["route"],
                "historical scoring",
            )
            token = plan["base"]["files"]["tokenizer.json"]
            tpl = plan["base"]["files"]["tokenizer_config.json"]
            if "chat_template.json" in plan["base"]["files"]:
                tpl = digest([tpl, plan["base"]["files"]["chat_template.json"]])
            teacher = (
                "none"
                if config0["guidance"] == "none"
                else ("EMA+solution" if "ema_new" in config0 else "B0+solution")
            )
            ev = dict(
                engine=p["eval"],
                external=p["scorers"]["external"],
                evaluation_mode=p.get("eval_mode", UNKNOWN),
                slots=p.get("eval_slots", UNKNOWN),
            )
            results = x / "results.csv"
            if results.exists():
                with results.open() as f:
                    metrics = [
                        {
                            k: row[k]
                            for k in ("bench", "budget", "k", "slots", "Avg", "Pass")
                            if k in row
                        }
                        for row in csv.DictReader(f)
                        if row.get("arm") == arm
                    ]
            else:
                metrics = []
            if metrics:
                ev["slots"] = [
                    {k: v for k, v in r.items() if k not in ("Avg", "Pass")}
                    for r in metrics
                ]
            a = axes(plan, dict(policy=name, teacher=teacher), ev, rule, token, tpl)
            if m == "isdpo":
                check(
                    plan["code"] == "bec386bd9788baa42a89adc07d25fe13f279adf0"
                    and plan["config_sha"]
                    == "39d1c97d1078df35884dce798de72749e11baa062d170ce4648bc1b861acb26e",
                    "unmapped historical I-SDPO",
                )
            # Do not change the schema-1 protocol digest or historical run IDs.
            key = "history-" + digest([x.name, arm, plan["code"]])[:32]
            environment = dict(
                gpu=cards[0].get("name", UNKNOWN) if cards else UNKNOWN,
                count=len(cards) or UNKNOWN,
                driver=cards[0].get("driver", UNKNOWN) if cards else UNKNOWN,
                versions=p.get("versions", UNKNOWN),
                cuda=UNKNOWN,
                attention=UNKNOWN,
            )
            yield dict(
                schema=1,
                id=key,
                parent=UNKNOWN,
                server="lab",
                method=m,
                mixed_recipe=METHODS[m]["mixed"],
                model=model,
                seed=config0["seed"],
                status=s["phase"],
                axes=a,
                protocol=protocol(a),
                environment=environment,
                environment_id=digest(environment),
                source=dict(
                    commit=p["commit"],
                    branch=UNKNOWN,
                    dirty=UNKNOWN,
                    content=digest(p["code"]),
                ),
                method_id=digest([a["method"], a["teacher"], a["loss"]]),
                config=config0,
                metrics=metrics,
                steps=len(commits),
                origin=dict(
                    run=x.name,
                    arm=arm,
                    protocol_sha=sha(x / "protocol.json"),
                    plan_sha=sha(d / "plan.json"),
                    last_sha=sha(commits[-1]),
                    checkpoint_sha=last["sha"],
                    result_sha=sha(results) if results.exists() else UNKNOWN,
                ),
                start=UNKNOWN,
                end=UNKNOWN,
                runtime=UNKNOWN,
            )


def missing(x):
    if isinstance(x, dict):
        return not x or any(missing(v) for v in x.values())
    if isinstance(x, list):
        return not x or any(missing(v) for v in x)
    return x == UNKNOWN


def compare(left, right, vary=()):
    variables = set(vary)
    check(
        variables
        <= {
            "method",
            "loss",
            "teacher",
            "epoch",
            "seed",
            "router",
            "batch",
            "sampling",
            "group",
            "optimizer",
            "scheduler",
        },
        "unknown variable",
    )
    if "method" in variables:
        variables.update(["teacher", "loss", "mixed_recipe"])
    rows = {}
    flags = set()

    def visit(key, x, y, category):
        if isinstance(x, dict) and isinstance(y, dict) and x and y:
            for k in sorted(x.keys() | y.keys()):
                absent = "N/A" if category == "VARIABLE" else UNKNOWN
                visit(key + "." + k, x.get(k, absent), y.get(k, absent), category)
            return
        reason = (
            "MISSING" if missing(x) or missing(y) else "SAME" if x == y else category
        )
        flags.add(reason)
        rows[key] = dict(reason=reason, left=x, right=y)

    for key in sorted(left["axes"].keys() | right["axes"].keys()):
        reason = (
            "VARIABLE"
            if key in variables
            else "EVAL" if key == "evaluation" else "TRAIN"
        )
        visit(
            key, left["axes"].get(key, UNKNOWN), right["axes"].get(key, UNKNOWN), reason
        )
    visit("environment", left["environment"], right["environment"], "PLATFORM")
    visit(
        "source",
        left["source"].get("content", UNKNOWN),
        right["source"].get("content", UNKNOWN),
        "SOURCE",
    )
    if any(x.get("operation", "train") == "eval" for x in (left, right)):
        visit(
            "evaluation.weight",
            left.get("input_weight", UNKNOWN),
            right.get("input_weight", UNKNOWN),
            "EVAL",
        )
    if "TRAIN" in flags:
        status, advice = (
            "TRAINING_PROTOCOL_MISMATCH",
            "统一非预期训练条件后重训，或重新声明变量",
        )
    elif "EVAL" in flags:
        status, advice = "EVAL_MISMATCH", "保留 checkpoint，核实训练条件后统一外评"
    elif (
        "MISSING" in flags
        or "SOURCE" in flags
        or any(x["status"] not in ("COMPLETE", "SUCCEEDED") for x in (left, right))
    ):
        status, advice = (
            "INSUFFICIENT_EVIDENCE",
            "核实缺失字段、源码差异和完成状态，不自动复用",
        )
    elif "PLATFORM" in flags:
        status, advice = (
            "MATCHED_PROTOCOL_CROSS_PLATFORM",
            "可作历史参照，建议补同平台直接对照，不保证统计等价",
        )
    else:
        status, advice = (
            "MATCHED_PROTOCOL",
            "可复用相同口径的历史结果，复核声明变量与源码差异",
        )
    return dict(
        interpretation=(
            {
                frozenset(("isdpo-kbat", "m1-f")): "全错整套方案比较",
                frozenset(ISD_METHODS): "Mixed 同时改变标准化、负优势 dual-clip、B0 KL",
            }.get(frozenset((left.get("method"), right.get("method"))), "逐字段比较")
        ),
        metric_snapshots=[left.get("metrics", []), right.get("metrics", [])],
        ids=[left["id"], right["id"]],
        status=status,
        advice=advice,
        fields=rows,
        flags=sorted(flags),
    )


def put(store, r):
    p = store / "index" / (valid(r["id"]) + ".json")
    check(
        {
            "schema",
            "id",
            "protocol",
            "axes",
            "environment",
            "method",
            "source",
            "model",
            "seed",
            "status",
            "server",
            "config",
            "method_id",
            "environment_id",
        }
        <= r.keys(),
        "incomplete record",
    )
    check(
        digest(r["environment"]) == r["environment_id"],
        "invalid environment fingerprint",
    )
    check(
        r["schema"] == 1 and r["protocol"] == protocol(r["axes"]),
        "invalid schema or protocol",
    )
    check(r["method"] in METHODS, "unknown experiment method")
    cfg = r["config"]
    raw = cfg.get("recipe", cfg)
    if r["method"] in ISD_METHODS or raw.get("arm") == ARM:
        name = r["method"]
        check(name in ISD_METHODS, "I-SDPO result alias")
        expected = read(CFG / (name + ".json"))
        check(
            all(raw[k] == v for k, v in expected.items()),
            "unknown or mismatched I-SDPO version",
        )
        if "scientific_id" not in cfg:
            check(
                name == "isdpo"
                and digest(raw)
                == "39d1c97d1078df35884dce798de72749e11baa062d170ce4648bc1b861acb26e"
                and r["source"]["commit"]
                in (
                    "bec386bd9788baa42a89adc07d25fe13f279adf0",
                    "a266b7860a5460f3c1982f6572e8ae82cc755957",
                ),
                "unbound history",
            )
        else:
            check(
                name == cfg["method"]
                and cfg["components"]["mixed"] == METHODS[name]["mixed"]
                and cfg["scientific_id"]
                == digest(
                    [
                        r["model"],
                        name,
                        raw,
                        cfg["guard"],
                        METHODS[name]["mixed"],
                        cfg["order"],
                    ]
                ),
                "changed science identity",
            )
    check(not (store / "jobs" / r["id"]).exists(), "local experiment ID already owned")
    if p.exists():
        check(read(p) == r, "ID collision, preserve both sources: " + r["id"])
        return "duplicate"
    write(p, r, True)
    return "imported"


def export(store, r, out, tier):
    check(r["status"] not in ("RUNNING", "STARTING", "STOPPING"), "active experiment")
    out.mkdir(parents=True, exist_ok=False)
    write(out / "experiment.json", r, True)
    write(
        out / "summary.json",
        dict(
            status=r["status"],
            metrics=r.get("metrics", []),
            progress=r.get("steps", UNKNOWN),
        ),
        True,
    )
    base = store / "jobs" / valid(r["id"])
    if tier > 1:
        check(
            base.is_dir() and not out.resolve().is_relative_to(base.resolve()),
            "local job payload required",
        )
        candidates = [
            p
            for p in base.rglob("*")
            if p.is_file() and ".git" not in p.parts and not p.is_symlink()
        ]
        states = sorted(
            p for p in candidates if re.fullmatch("state-[0-9]+[.]pt", p.name)
        )
        for p in candidates:
            rel = p.relative_to(base)
            if not any(
                k in rel.parts for k in ("runs", "eval", "checkpoints", "cache", "logs")
            ):
                continue
            if (
                any(
                    k in rel.parts
                    for k in (
                        "home",
                        "tmp",
                        "jit",
                        "third_party",
                        ".ssh",
                        ".cache",
                        "build",
                    )
                )
                or p.name.startswith(".env")
                or p.suffix in (".pem", ".key")
            ):
                continue
            if tier == 2 and not (
                (
                    "final" in rel.parts
                    or "kbat1024" in rel.parts
                    and "cache" in rel.parts
                    or p.name in ("commit-064.json", "step-064.json", "result.json")
                    or "eval" in rel.parts
                    or "checkpoints" in rel.parts
                    or p in states[-1:]
                    or p.name
                    in (
                        "model.json",
                        "complete.json",
                        "metrics.json",
                        "final-files.json",
                    )
                    or "online" in rel.parts
                    and p.suffix == ".json"
                )
            ):
                continue
            check(p.resolve().is_relative_to(base.resolve()), "archive escape")
            dest = out / "payload" / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dest)
    items = {str(p.relative_to(out)): sha(p) for p in out.rglob("*") if p.is_file()}
    write(out / "checks.json", items, True)
    return dict(
        id=r["id"], files=len(items), tier=tier, digest=sha(out / "checks.json")
    )


def ingest(store, folder):
    files = read(folder / "checks.json")
    check("experiment.json" in files and "summary.json" in files, "incomplete archive")
    for k, v in files.items():
        p = folder / k
        check(
            not Path(k).is_absolute()
            and ".." not in Path(k).parts
            and p.resolve() == p.absolute()
            and sha(p) == v,
            "archive integrity " + k,
        )
    return put(store, read(folder / "experiment.json"))


def trajectory(model, method, rows=None):
    policy = METHODS[method]["policy"]
    if rows is None:
        rows = read(core.asset(model + "/" + method + "/chain.json"))
    for z in rows:
        step = z["step"]
        r = z["receipt"]
        for i, key in enumerate(step["batch"]["ids"]):
            slot = slice(8 * i, 8 * i + 8)
            yield dict(
                schema=1,
                problem=key,
                epoch=step["batch"]["epoch"],
                step=step["step"],
                policy=policy,
                research_method=method,
                router=VERSION,
                before=step["before"],
                after=step["post_version"],
                rollout=step["keys"][slot],
                reward=r["rewards"][slot],
                action=r["actions"][i],
                mask=r["masks"][i],
                supervision=r["actions"][i] if any(r["masks"][i]) else None,
            )


def manifest(c, server, source, label, parent, op="train"):
    import importlib.metadata as md

    recipe = c["recipe"]
    meta = c["components"]
    plan = dict(
        base=c["model_config"]["base"],
        config=recipe,
        order_sha=c["order"],
        online=c["budget"]["slots"],
    )
    a = axes(plan, meta, c["evaluation"], c["scorer"], c["tokenizer"], c["template"])
    a["implementation"] = c["guard"]
    a["mixed_recipe"] = meta["mixed"]

    env = dict(
        gpu=UNKNOWN,
        count=UNKNOWN,
        driver=UNKNOWN,
        cuda=UNKNOWN,
        attention=UNKNOWN,
        versions={k: md.version(k) for k in c["model_config"]["env"]},
    )
    return dict(
        schema=1,
        id=ident(server),
        name=valid(label),
        parent=valid(parent) if parent else None,
        operation=op,
        server=server,
        method=c["method"],
        model=c["model"],
        seed=c["seed"],
        status="PLANNED",
        axes=a,
        protocol=protocol(a),
        scientific_id=c["scientific_id"],
        mixed_recipe=meta["mixed"],
        environment=env,
        environment_id=digest(env),
        method_id=digest([meta, a["loss"], a["teacher"]]),
        source=source,
        config=c,
        created=now(),
        start=UNKNOWN,
        end=UNKNOWN,
        runtime=UNKNOWN,
        checkpoint=UNKNOWN,
        evaluation_result=UNKNOWN,
        metrics=[],
        steps=0,
    )


def get(store, key):
    key = valid(key)
    job = store / "jobs" / key
    p = store / "index" / (key + ".json")
    if p.is_file():
        return read(p)
    record = read(job / "experiment.json")
    folder = job / "runs" / key
    if not (folder / "current.json").exists():
        return record
    token = valid(read(folder / "current.json")["token"])
    attempt = folder / "attempts" / token
    req = read(attempt / "request.json")
    state = (
        read(attempt / "status.json")
        if (attempt / "status.json").exists()
        else dict(status="STARTING")
    )
    record.update(
        status=state["status"],
        start=state.get("started", UNKNOWN),
        end=state.get("ended", UNKNOWN),
        runtime=state.get("elapsed", UNKNOWN),
        attempt=token,
        heartbeat=state.get("heartbeat", UNKNOWN),
        launch=dict(
            timeout=req["timeout"],
            action=req["operation"],
            resume=req["resume"],
            topology=req["ids"],
            command=(
                read(attempt / "command.json")
                if (attempt / "command.json").exists()
                else UNKNOWN
            ),
        ),
        logs=dict(
            console_bytes=(
                (attempt / "console.log").stat().st_size
                if (attempt / "console.log").exists()
                else 0
            ),
            exit=state.get("returncode", UNKNOWN),
            clean=state.get("children_clean", UNKNOWN),
        ),
    )
    if (attempt / "environment.json").exists():
        record["environment"] = read(attempt / "environment.json")
        record["environment_id"] = digest(record["environment"])
    path = Path(req["checkout"])
    if record["method"] in ISD_METHODS:
        project = path / "runs/research" / ISD
        train = project / "worktree/runs/train" / (ISD + "-" + ARM)
        if (project / "protocol.json").is_file():
            live = read(project / "protocol.json")
            check(
                live.get("research_method") == record["method"]
                and live["training"][ARM] == record["config"]["recipe"],
                "wrong result arm",
            )
        if (project / "results.csv").exists():
            with (project / "results.csv").open() as f:
                record["metrics"] = [
                    dict(row, research_method=record["method"])
                    for row in csv.DictReader(f)
                    if row["arm"] == ARM
                ]
            record["evaluation_result"] = str(project / "results.csv")
    else:
        train = path / "runs/train/1024" / record["model"] / key / record["method"]
    commits = sorted(train.glob("commit-???.json"))
    if commits:
        latest = read(commits[-1])
        record.update(
            steps=len(commits),
            updates=latest["updates"],
            checkpoint=str(train / latest["file"]),
            checkpoint_sha=latest["sha"],
        )
    if (train / "complete.json").exists():
        record["final"] = read(train / "complete.json")
    if record["operation"] == "eval" and state["status"] == "SUCCEEDED":
        record.update(
            metrics=read(attempt / "result.json")["summary"],
            evaluation_result=str(attempt / "result.json"),
        )
    return record


def keys(store):
    return sorted(
        {p.stem for p in (store / "index").glob("*.json")}
        | {p.parent.name for p in (store / "jobs").glob("*/experiment.json")}
    )
