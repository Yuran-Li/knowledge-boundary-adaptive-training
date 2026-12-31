from tools import *
import struct, re, hashlib
from safetensors.torch import load_file

GEMMA = False
BASE = read(Path(__file__).with_name("model.json"))
WEIGHT = "adapter_model.safetensors"
CONFIG = "adapter_config.json"
fsync = sync


def setup(model):
    from transformers import AutoModelForCausalLM
    from peft import get_peft_model, LoraConfig

    assert torch.cuda.device_count() == 1
    random.seed(42)
    torch.manual_seed(42)
    base = AutoModelForCausalLM.from_pretrained(
        str(model),
        local_files_only=True,
        **(
            dict(torch_dtype=torch.bfloat16, attn_implementation="sdpa")
            if GEMMA
            else dict(dtype=torch.bfloat16)
        ),
    ).to("cuda")
    base.eval()
    probe = None
    with torch.no_grad():
        ref = None
    modules = "q_proj k_proj v_proj o_proj gate_proj up_proj down_proj".split()
    net = get_peft_model(
        base,
        LoraConfig(
            r=64,
            lora_alpha=128,
            target_modules=modules,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    net.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    for n, p in net.named_parameters():
        assert p.requires_grad == ("lora_" in n)
        assert p.dtype == (torch.float32 if p.requires_grad else torch.bfloat16)
    params = [p for p in net.parameters() if p.requires_grad]
    assert sum((x.numel() for x in params)) == (119209984 if GEMMA else 132120576) and (
        not net.get_output_embeddings().weight.requires_grad
    )
    drops = [
        m
        for name, m in net.named_modules()
        if "lora_dropout." in name and isinstance(m, torch.nn.Dropout)
    ]
    assert len(drops) == (34 if GEMMA else 36) * 7 and all((m.p == 0.05 for m in drops))
    net.train()
    assert all((m.training for m in drops))
    net.eval()
    assert all((not m.training for m in drops))
    return (net, params, probe, ref)


def fingerprint(state):
    hashobj = hashlib.sha256()
    for n, v in sorted(state.items()):
        hashobj.update(n.encode())
        hashobj.update(v.detach().cpu().contiguous().numpy().tobytes())
    return hashobj.hexdigest()


def adapter(net):
    from peft import get_peft_model_state_dict

    return {k: v.detach().cpu() for k, v in get_peft_model_state_dict(net).items()}


def save(net, dirpath, expected):
    net.save_pretrained(str(dirpath), save_embedding_layers=False)
    cfg = read(dirpath / CONFIG)
    cfg["base_model_name_or_path"] = BASE["id"]
    (dirpath / CONFIG).write_text(js(cfg))
    file = dirpath / "adapter_model.safetensors"
    saved = load_file(str(file))
    assert fingerprint(saved) == expected
    return sha(file)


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


def publish_adapter(path, save, validate):
    """Only a complete checked PEFT pair may become visible to samplers."""
    check(path.resolve() == path and not path.exists(), "adapter destination")
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".adapter-", dir=path.parent))
    saved = save(stage)
    validate(stage)
    for f in (CONFIG, WEIGHT):
        fsync(stage / f)
    fsync(stage)
    os.rename(stage, path)
    fsync(path.parent)
    return saved
