"""Lab-side, explicit CPU-only installation of one trusted immutable release."""
import argparse, json, os, re, shlex, subprocess as sp, sys, time
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research import update, source
from src.kbat.common import check, sha

SSH=["-oBatchMode=yes","-oStrictHostKeyChecking=yes","-oForwardAgent=no",
     "-oClearAllForwardings=yes","-oIdentitiesOnly=yes","-oIdentityAgent=none","-oControlPath=none",
     "-oUpdateHostKeys=no","-oConnectTimeout=15","-oServerAliveInterval=30","-oServerAliveCountMax=3"]
INSTALL=r"""
missing=()
command -v rsync >/dev/null || missing+=(rsync)
command -v zstd >/dev/null || missing+=(zstd)
/usr/bin/python3 -IB -c 'import ctypes;ctypes.CDLL("libfribidi.so.0")' 2>/dev/null || missing+=(libfribidi0)
if (( ${#missing[@]} ));then
    test "$(id -u)" = 0 && grep -qx 'ID=ubuntu' /etc/os-release || exit 5
    apt-get update
    args=(--no-install-recommends --no-remove --no-upgrade install "${missing[@]}")
    plan=$(LC_ALL=C apt-get -s "${args[@]}")
    awk '/^Inst / && ($2 !~ /^(rsync|libfribidi0|zstd|libpopt0|libxxhash0)(:amd64)?$/ || $3 ~ /^\[/){exit 1}' <<<"$plan"
    DEBIAN_FRONTEND=noninteractive apt-get -y "${args[@]}"
fi
"""
def parse(argv):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--target",required=True,help="trusted SSH alias with pinned host key")
    p.add_argument("--bundle",type=Path,required=True)
    p.add_argument("--sha256",required=True,help="trusted external digest of SHA256SUMS")
    p.add_argument("--root",type=Path,default=Path("/workspace/k"))
    p.add_argument("--install-missing-system-deps",action="store_true")
    p.add_argument("--cpu-only",action="store_true",help="execute, otherwise local preview")
    a=p.parse_args(argv)
    check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}",a.target),"SSH alias only")
    check(a.root.is_absolute() and len(a.root.parts)>=3 and len(bytes(a.root))<=56
          and re.fullmatch(r"(/[A-Za-z0-9][A-Za-z0-9._-]*)+",str(a.root)),"unsafe/long root")
    check(re.fullmatch("[a-f0-9]{64}",a.sha256) and a.bundle.is_absolute(),"digest and absolute bundle required")
    return a


def host(a,cmd,**kw):
    return sp.run(["ssh",*SSH,"-T",a.target,"bash -euo pipefail -c "+shlex.quote("umask 077\n"+cmd)],check=True,**kw)


def transfer(a,partial):
    sp.run(["rsync","-rtp","--partial","--no-links","--checksum","--info=progress2,stats2",
            "-e",shlex.join(["ssh",*SSH]),str(a.bundle)+"/",a.target+":"+str(partial)+"/"],check=True)


def guard_report(r,need):
    check(r["status"]=="TARGET_CAPACITY_PASS" and not r["errors"] and r["target"] and
          r["device_inventory"]=="PASS" and r["landlock_abi"]>=2 and len(r["cards"])==8
          and r["resources"]["shm_free"]>=96<<30 and r["free"]>=need,"target gates or deployment space")


def workflow(a,rev,total):
    root=a.root
    prefix=root.parent
    work=prefix/(".deploy-"+root.name)
    dist=work/a.sha256
    partial=work/(a.sha256+".partial")
    probe=work/"preflight.py"
    start=time.monotonic()
    def mark(phase):
        print(json.dumps(dict(phase=phase,elapsed_s=round(time.monotonic()-start,2),
                              target=a.target,root=str(root),logs=str(work),revision=rev)),flush=True)
    need=max(150<<30,total+(110<<30))
    mark("SSH")
    sp.run(["sftp","-q",*SSH,"-b","-",a.target],input=b"pwd\n",check=True,timeout=45)
    # A single ssh transport holds the advisory lock across preflight and rsync.
    lock=f"""umask 077
test "$(realpath -e {prefix})" = {prefix} && test -x /usr/bin/python3 || exit 4
test ! -L {work} || exit 4
mkdir -m700 -p {work}
test -O {work} && test "$(stat -c %a {work})" = 700 || exit 4
exec 9>>{work}/lock
flock -n 9 || exit 6
echo LOCKED
cat >/dev/null"""
    proc=sp.Popen(["ssh",*SSH,"-T",a.target,lock],stdin=sp.PIPE,stdout=sp.PIPE)
    def remote(cmd,**kw):
        check(proc.poll() is None,"lost deployment lock")
        return host(a,cmd,**kw)
    try:
        check(proc.stdout.readline().strip()==b"LOCKED","busy or wrong target")
        remote(f"""test ! -L {root} && test ! -L {dist} && test ! -L {partial} || exit 7
if test -e {root};then
    test -f {work}/ACTIVE && test "$(cat {work}/ACTIVE)" = {a.sha256} && test -d {dist} || exit 7
    test ! -e {root}/.stage1-started
fi
test ! -e {work}/ACTIVE || {{ test -d {root} && test "$(cat {work}/ACTIVE)" = {a.sha256} || exit 7; }}
test ! -e {partial} || test -z "$(find {partial} ! -type d ! -type f -print -quit)"
test ! -e {dist} || test -z "$(find {dist} ! -type d ! -type f -print -quit)"
""")
        mark("preflight")
        f=a.bundle/"stage1/preflight.py"
        remote(f"cat >{probe}.tmp && echo '{sha(f)}  {probe}.tmp'|sha256sum -c --quiet - && mv -T {probe}.tmp {probe}",input=f.read_bytes())
        if a.install_missing_system_deps:
            remote(INSTALL)
        raw=remote(f"""cd {work}
file=capacity-$(date +%s%N).json
/usr/bin/python3 -IB {probe} --target --path {prefix} --save "$file" > "$file.log" || {{ cat "$file.log" >&2;exit 3; }}
cp "$file" capacity.tmp && mv -T capacity.tmp capacity.json
cat "$file"
df -B1 --output=avail . |tail -1""",capture_output=True)
        doc,free=raw.stdout.decode().rstrip().rsplit("\n",1)
        guard_report(dict(json.loads(doc),free=int(free)),need)
        mark("TARGET_CAPACITY_PASS")
        verify=f"""echo '{a.sha256}  SHA256SUMS'|sha256sum --quiet -c -
sha256sum --quiet -c SHA256SUMS
test "$(find . -type f | wc -l)" = "$(($(wc -l <SHA256SUMS)+1))"
test "$(cat REVISION)" = {rev}
test "$(git -C code/{rev} rev-parse HEAD)" = {rev}
test -z "$(git --no-optional-locks -C code/{rev} status --porcelain -uall)"
"""
        if remote(f"if test -d {dist};then echo ready;else mkdir -p {partial};echo upload;fi",capture_output=True).stdout.strip()==b"upload":
            mark("transfer")
            transfer(a,partial)
            remote(f"cd {partial}\n"+verify+f"mv -Tn {partial} {dist}\ntest ! -e {partial}")
        else:
            remote(f"cd {dist}\n"+verify)
        mark("verified")
        remote(f"""cd {dist}/code/{rev}
export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=void HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export KBAT_PYTHON={root}/runtime/env/bin/python
log={work}/cpu-$(date +%s%N).log
echo "$log"
if test ! -e {root};then
    # Keep a failed new installation for diagnosis. Reuse the verified package.
    trap 'if test -d {root} && test ! -e {work}/ACTIVE;then mv -Tn {root} {work}/failed-$(date +%s%N);fi' ERR
    bash research/restore.sh {dist} {root} >"$log" 2>&1
else
    ./kbatctl cpu --platform vast --root {root} --kit {dist}/stage1 >"$log" 2>&1
fi
/usr/bin/python3 -IB - <<'END'
import json,hashlib,pathlib
p=pathlib.Path
q=json.loads(p("{root}/v2-cpu/{rev}.json").read_bytes())
b=p(q["path"]).read_bytes()
x=json.loads(b)
if hashlib.sha256(b).hexdigest()!=q["sha256"] or x["source"]["commit"]!="{rev}" or x["status"]!="CPU_PASS":raise ValueError("receipt")
END
for part in first second;do
    ./kbatctl smoke --platform vast --root {root} --kit {dist}/stage1 --store {work}/preview --isdpo-method isdpo-kbat --smoke-id {a.sha256} --split-resume "$part" >{work}/"$part".json
done
test ! -e {work}/preview && test ! -e {root}/.stage1-started || exit 3
echo {a.sha256} >{work}/ACTIVE.tmp
mv -T {work}/ACTIVE.tmp {work}/ACTIVE
""")
        mark("CPU_PASS / GPU_RUNTIME_PENDING")
    finally:
        proc.stdin.close()
        proc.wait(timeout=30)


def main(argv):
    a=parse(argv)
    update.safe(a.bundle)
    update.parse(a.bundle,a.sha256)
    rev=update.safe(a.bundle/"REVISION").read_text().strip()
    check(re.fullmatch("[a-f0-9]{40}",rev) and source.inspect()["commit"]==rev,"use matching checkout")
    update.verify(a.bundle,a.sha256,rev)
    total=sum(f.stat().st_size for f in update.paths(a.bundle).values())
    print(json.dumps(dict(target=a.target,root=str(a.root),commit=rev,bytes=total,execute=a.cpu_only)),flush=True)
    if a.cpu_only:
        try:workflow(a,rev,total)
        except Exception:
            print("After inspecting the failed phase, resume with",shlex.join(["./kbatctl","deploy",*argv]),file=sys.stderr)
            raise


if __name__=="__main__":
    try:main(sys.argv[1:])
    except sp.CalledProcessError as e:
        print("BLOCKED",e.returncode,(e.stderr or b"")[-2000:].decode(errors="replace"),file=sys.stderr)
        sys.exit(3)
