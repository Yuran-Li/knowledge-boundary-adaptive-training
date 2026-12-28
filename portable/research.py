"""Offline, single-commit snapshot interchange. Only install reviewed code with a trusted SHA."""
import ast,sys,os,subprocess,hashlib,json,re,tempfile,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from isd_assets import *
from foundation import COMMIT,PINS
ALLOWED={'src/kbat/'+k+'.py' for k in ['bikl','g8','objectives','methods','absorb','phase1_routing','prompts']}
CFG='configs/isdpo_research.json'
def binding():
    return dict(main=COMMIT,base=BASE,protocol=PROTOCOL,fresh=PIN['fresh'],asset_lock=sha(PINS/'assets.json'),platform=sha(HERE/'PACKAGE.sha256'))
def status(w):
    head=git(w,'rev-parse','HEAD').decode().strip()
    dirty=git(w,'status','--porcelain=v1','-uall').decode().splitlines()
    changes=git(w,'diff','--no-renames','--name-only',BASE,head).decode().splitlines()
    return dict(revision=head,dirty=dirty,changed=changes,binding=binding())
def scan(s):
    require(len(s)<512000 and not re.search(r'BEGIN .{0,12}PRIVATE KEY|gh[pousr]_\w{24}|github_pat_\w+|hf_\w{22}|sk-[A-Za-z0-9_-]{20}|AKIA[A-Z0-9]{16}|(?i:password|api_key|access_token)\s*[:=]\s*["\x27]\S+',s),'private or oversized material')
def imports(code):
    found=set()
    for n in ast.walk(ast.parse(code)):
        if isinstance(n,ast.Import):found.update(a.name.split('.')[0] for a in n.names)
        if isinstance(n,ast.ImportFrom) and not n.level:found.add((n.module or '').split('.')[0])
        if isinstance(n,ast.Call) and getattr(n.func,'id','') in ('__import__','exec','eval'):found.add('_dynamic_')
    return found
def inspect(w,p):
    require(p['binding']==binding(),'incompatible environment, assets, protocol or infrastructure')
    scan(p['commit'])
    require(git(w,'hash-object','-t','commit','--stdin',data=p['commit'].encode()).decode().strip()==p['revision'],'commit identity')
    require(p['files'] and set(p['files'])<=ALLOWED|{CFG},'dependencies require Layer 1 review, models/data Layer 2, runtime or protocol Layer 3')
    for k,s in p['files'].items():
        scan(s)
        if k==CFG:
            require(isinstance(json.loads(s),dict) and any('isdpo_research.json' in code for f,code in p['files'].items() if f!=k),'JSON requires a matching consumer')
            continue
        original=git(w,'show',BASE+':'+k).decode()
        added=imports(s)-imports(original)-sys.stdlib_module_names-{'torch','numpy'}
        require(not added,'new imports require software review (Layer 1): '+repr(added))
        compile(s,k,'exec')
def export(w,out):
    st=status(w)
    require(not st['dirty'],'dirty files must be reviewed and committed '+repr(st['dirty']))
    require(set(st['changed'])<=ALLOWED|{CFG},'unsupported change: review software, assets or protocol '+repr(st['changed']))
    rev=st['revision']
    payload=dict(binding=binding(),revision=rev,commit=git(w,'cat-file','commit',rev).decode(),
        files={f:git(w,'show',rev+':'+f).decode() for f in st['changed']})
    inspect(w,payload)
    require(status(w)==st,'concurrent edit')
    with safe(out).open('x') as f:json.dump(payload,f,ensure_ascii=False,sort_keys=True)
    return dict(revision=rev,files=st['changed'],bytes=out.stat().st_size,sha256=sha(out))
def apply(w,p):
    inspect(w,p);rev=p['revision']
    for k,s in p['files'].items():
        safe(w/k).write_text(s)
    git(w,'add','--',*p['files'])
    tree=git(w,'write-tree').decode().strip()
    require(p['commit'].splitlines()[0]=='tree '+tree,'unexpected tree, missing base or changed executable bits')
    require(git(w,'hash-object','-t','commit','-w','--stdin',data=p['commit'].encode()).decode().strip()==rev,'bad object')
    (w/'.git/shallow').write_text(BASE+'\n'+rev+'\n')
    git(w,'update-ref','HEAD',rev,BASE)
    require(not git(w,'status','--porcelain'),'dirty revision')
def get_revision(root,rev):
    require(re.fullmatch('[0-9a-f]{40}',rev) and rev!=BASE,'expected full research commit')
    item=load(cat(root)/'revisions'/(rev+'.json'))
    require(item['binding']==binding() and item['revision']==rev,'reinstall after compatibility review')
    return item
def apply_revision(root,w,rev):
    apply(w,get_revision(root,rev))
def install(root,pkg,checksum,trial_only=None):
    checked(pkg,checksum);p=load(pkg)
    require(re.fullmatch('[0-9a-f]{40}',p['revision']) and p['revision']!=BASE,'invalid revision')
    require(p['binding']==binding(),'incompatible packages')
    fd=lock(root/'stage0c/control.lock')
    try:
        store=trial_only or cat(root)/'revisions';store.mkdir(exist_ok=True)
        out=safe(store/(p['revision']+'.json'))
        require(not out.exists(),'already installed, choose by --revision')
        with tempfile.TemporaryDirectory(dir=cat(root)) as tmp:
            work=Path(tmp);tree=work/'trial'
            x=make(root,tree,original=True);w=x/'worktree'
            apply(w,p)
            # Compile and resolve the new plan without running trainers or opening devices.
            clean=env(root,work)
            cmd=['/usr/bin/python3','-IB',HERE/'isd_sandbox.py',root,work,tree]
            reply=subprocess.check_output(cmd,env=clean,cwd=work,timeout=180)
            proposed=json.loads(reply);expected=load(x/(ARM+'.json'));expected['code']=p['revision']
            require(proposed==expected,'training plan changed: reseal protocol, data, evaluation and caches')
            p.update(plan=proposed,source_sha256=checksum)
        dump(out,p)
        return dict(status='INSTALLED_FOR_REVIEW',revision=p['revision'],files=list(p['files']),gpu='GPU_RUNTIME_PENDING')
    finally:os.close(fd)
def command(root,a):
    verify(root)
    if a.op=='checkout':
        checkout(root,safe(a.source),a.revision);result=status(a.source)
    elif a.op=='status':result=status(safe(a.source))
    elif a.op=='export':result=export(safe(a.source),safe(a.package))
    elif a.op=='install':result=install(root,safe(a.package),a.sha256)
    else:raise Blocked('unknown operation')
    print(json.dumps(result,sort_keys=True))
