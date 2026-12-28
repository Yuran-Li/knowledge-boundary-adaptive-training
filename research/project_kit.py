from pathlib import Path
import sys, json, tarfile, shutil, gzip

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.publication import project, require, sha, MEMBER, INDEX, LAB


def sub(p, old, new):
    s = p.read_text()
    assert s.count(old) == 1, old
    p.write_text(s.replace(old, new))


def refresh(f, names):
    rows = f.read_text().splitlines()
    assert names <= {line[66:] for line in rows}
    f.write_text(
        "".join(
            (sha(f.parent / line[66:]) + line[64:] if line[66:] in names else line)
            + "\n"
            for line in rows
        )
    )


old = Path(sys.argv[1])
dest = Path(sys.argv[2])
rt = Path(sys.argv[3])
require(
    old.is_absolute()
    and dest.is_absolute()
    and old.resolve() == old
    and dest.resolve() == dest
    and old != dest
)
require(
    sha(old / "stage1/SHA256SUMS")
    == sha(dest / "stage1/SHA256SUMS")
    == "61ce502c8b5c1c6c6ace8e55c3b7e2ec5800a05ecc1b59f592418720d1b1524c"
)
require((dest / ".new-v2-assembly").is_file() and not (dest / "REVISION").exists())
s = dest / "stage1"
kit = s / "kit"
tools = s / "portable"
target = dest / MEMBER
tmp = target.with_suffix(".projecting")
m, k = project(old / MEMBER, tmp, rt)
tmp.replace(target)
idx = target.with_name("fresh.json")
idx.write_text(json.dumps(m, sort_keys=True, ensure_ascii=False) + "\n")
f = tools / "isd_assets.py"
sub(f, INDEX, sha(idx))
sub(
    f,
    "    for f,h in p['pins'].items():checked(x/f,h)",
    f"""    # The original protocol above remains byte-pinned. Only its host scheduler is absent.
    require(p["pins"].pop("controller.py")=="{LAB}" and not (x/"controller.py").exists(),"Lab scheduler")
    p["pins"]["publication_only.py"]="{k}"
    for f,h in p['pins'].items():checked(x/f,h)""",
)
f = tools / "isd_adapt.py"
sub(
    f,
    "src=(x/'controller.py').read_text()",
    "src=(x/'publication_only.py').read_text()",
)
sub(f, "src[src.index('def snapshot(a):'):src.index('def position(a):')]", "src")
for p in [f, tools / "isd_assets.py"]:
    compile(p.read_bytes(), str(p), "exec")
refresh(tools / "PACKAGE.sha256", {"isd_assets.py", "isd_adapt.py"})
pkg = kit / "platform"
shutil.copyfile(tools / "PACKAGE.sha256", pkg / "PACKAGE.sha256")
archive = pkg / "stage0d.tar.gz"
with tarfile.open(archive) as src:
    names = src.getnames()
with archive.open("wb") as out, gzip.GzipFile(
    filename="", fileobj=out, mode="wb", mtime=0
) as gz, tarfile.open(fileobj=gz, mode="w|", format=tarfile.USTAR_FORMAT) as tar:
    for name in names:
        p = s / name
        info = tarfile.TarInfo(name)
        info.size = p.stat().st_size
        info.mode = 0o664 if name == "portable/PACKAGE.sha256" else 0o600
        with p.open("rb") as f:
            tar.addfile(info, f)
changes = {
    "isdpo/fresh.json",
    "isdpo/fresh.tar.zst",
    "platform/stage0d.tar.gz",
    "platform/PACKAGE.sha256",
}
refresh(kit / "SHA256SUMS", changes)
sub(s / "cpu.sh", sha(old / "stage1/kit/SHA256SUMS"), sha(kit / "SHA256SUMS"))
refresh(
    s / "SHA256SUMS",
    {"kit/" + f for f in changes}
    | {
        "kit/SHA256SUMS",
        "cpu.sh",
        "portable/isd_assets.py",
        "portable/isd_adapt.py",
        "portable/PACKAGE.sha256",
    },
)
print(
    json.dumps(
        dict(
            manifest=sha(s / "SHA256SUMS"),
            kit=sha(kit / "SHA256SUMS"),
            tools=sha(tools / "PACKAGE.sha256"),
            cpu=sha(s / "cpu.sh"),
            helpers=k,
            index=sha(idx),
            archive=sha(target),
        ),
        indent=2,
    )
)

require(
    sha(s / "SHA256SUMS")
    == "6e84f59fc8cc56b8d47888197ab0fb18fc6532159e3361ba22cbda7d90eaddc7"
)
(dest / ".new-v2-assembly").unlink()
