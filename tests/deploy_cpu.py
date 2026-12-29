"""Exercise the actual deploy shell locally with a synthetic target. No SSH or GPU."""
import os, json, sys, tempfile, hashlib, subprocess as sp, shutil
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research import deploy as d

def reject(fn,*args):
    try:fn(*args)
    except (OSError,ValueError,RuntimeError,sp.CalledProcessError):return
    raise AssertionError("unexpected success")

def fake_host(a,cmd,**kw):
    if a.target!="fixture":raise ValueError("identity")
    if "df -B1" in cmd:
        return sp.CompletedProcess([],0,stdout=json.dumps(doc).encode()+b"\n"+str(free).encode()+b"\n")
    if "bash research/restore.sh" in cmd:
        if failcpu:cmd=cmd.replace("bash research/restore.sh", "mkdir "+str(root)+" && false #")
    return real_run(["bash","-euo","pipefail","-c","umask 077\n"+cmd],check=True,**kw)

def fake_send(a,path):
    hits.append("transfer")
    if interrupt:
        (path/"REVISION").write_text("partial")
        raise OSError("disconnected")
    real_run(["rsync","-rtp","--checksum",str(a.bundle)+"/",path],check=True)
    if corrupt:(path/"REVISION").write_text("bad")

real_popen,real_run=sp.Popen,sp.run
def fake_open(cmd,*args,**kwargs):
    if cmd[0]=="ssh":
        assert "-oStrictHostKeyChecking=yes" in cmd and "-oForwardAgent=no" in cmd
        cmd=["bash","-c",cmd[-1]]
    return real_popen(cmd,*args,**kwargs)
def mock_run(cmd,*args,**kwargs):
    if cmd[0]=="sftp":return sp.CompletedProcess([],0)
    assert cmd[0]!="ssh"
    return real_run(cmd,*args,**kwargs)

assert __debug__ and not os.getenv("CUDA_VISIBLE_DEVICES")
with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
    p=Path(tmp)
    b=p/"full";b.mkdir()
    (b/"stage1").mkdir();(b/"stage1/preflight.py").write_text("# mock")
    x=p/"src";x.mkdir()
    (x/"research").mkdir()
    (x/"research/restore.sh").write_text('mkdir "$2"\n')
    (x/"kbatctl").write_text('#!/bin/bash\nexit 0\n');(x/"kbatctl").chmod(0o700)
    def git(*args):return sp.check_output(["git","-C",x,*args],text=True).strip()
    git("init","-q","--template=");git("add",".")
    git("-c","user.name=Test","-c","user.email=test@example.invalid","-c","core.hooksPath=/dev/null","commit","-qm","synthetic")
    rev=git("rev-parse","HEAD")
    src=b/"code"/rev;src.parent.mkdir();x.rename(src)
    (b/"REVISION").write_text(rev+"\n")
    (b/"SHA256SUMS").write_text("".join(d.sha(f)+"  "+str(f.relative_to(b))+"\n" for f in b.rglob("*") if f.is_file()))
    h=d.sha(b/"SHA256SUMS");root=p/"k"
    args=["--bundle",str(b),"--target","fixture","--root",str(root),"--sha256",h]
    a=d.parse(args)
    reject(d.parse,args+["--target","bad;alias"])
    reject(d.parse,args+["--root","/tmp/"+"k"*60])
    reject(d.update.verify,b,"1"*64,rev)
    doc=dict(status="TARGET_CAPACITY_PASS",target=True,errors=[],landlock_abi=4,cards=[None]*8,
             device_inventory="PASS",resources=dict(shm_free=96<<30))
    free=1;hits=[];failcpu=False;interrupt=False;corrupt=False
    original=fake_host
    def cpu(a,cmd,**kw):
        if "bash research/restore.sh" in cmd and not failcpu:
            # supply synthetic receipt for the shell verifier, not a real acceptance
            rec=p/"fake";rec.write_text(json.dumps(dict(source=dict(commit=rev),status="CPU_PASS")))
            prefix=f"""mkdir -p {root}/v2-cpu
echo '{json.dumps(dict(path=str(rec),sha256=d.sha(rec)))}' >{root}/v2-cpu/{rev}.json
"""
            cmd=cmd.replace("/usr/bin/python3 -IB - <<'END'",prefix+"/usr/bin/python3 -IB - <<'END'")
        return original(a,cmd,**kw)
    with patch.object(d,"host",cpu),patch.object(d,"transfer",fake_send),patch.object(sp,"Popen",fake_open),patch.object(sp,"run",mock_run):
        run=lambda:d.workflow(a,rev,100)
        a.target="wrong";reject(run);a.target="fixture"
        reject(run);free=256<<30
        doc["landlock_abi"]=1;reject(run);doc["landlock_abi"]=4
        root.mkdir();reject(run);root.rmdir()
        assert not hits
        interrupt=True;reject(run);interrupt=False
        corrupt=True;reject(run);corrupt=False
        assert not root.exists()
        failcpu=True;reject(run);failcpu=False
        assert not root.exists() and not (p/".deploy-k/ACTIVE").exists()
        assert len(list((p/".deploy-k").glob("failed-*")))==1
        run();run()
        assert (p/".deploy-k/ACTIVE").read_text().strip()==h and len(hits)==3
        (root/".stage1-started").touch();reject(run)
print("LOCAL_DEPLOY_SIMULATION_PASS")
