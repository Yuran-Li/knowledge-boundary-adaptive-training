"""Rehydrate the verified Git tree and the file closure. No symlinks to the source host."""
import os,sys,subprocess,tempfile,shutil,tarfile,hashlib,json,re,fcntl
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foundation import require,Blocked,sha,checked,load,dump,safe,git,lock,HERE,private_view,env,uid
ID='qwen1024-isdpo-bikl-g8-8k-level1-v1'
ARM='I-SDPO-1024'
BASE='bec386bd9788baa42a89adc07d25fe13f279adf0'
QNAME='qwen1024-phase2-native-minimal-b-g8-8k-level1-v1'
PIN={'fresh':'4c423371f877bc0898d26c459aaaf2c062062b1e20e576a152ca36b0dcd88438',
     'resume':'d9823765ea66b30b3ac4641dfed92092e2922633442b67448666a41c22b5cb67'}
KEYS='5c4d08e7f1d1a30aad37d6c333edf2c07a80f5dd46f2405885c1af8a4749db06'
PROTOCOL='83e07dcade168dfcf35a457339c3b2fd39635b80b5ff19174cbd1ea3dbc8e989'
def cat(root):return safe(root/'stage0c/isdpo')
def xdir(tree):return tree/'runs/research'/ID
def train(tree):return xdir(tree)/'worktree/runs/train'/(ID+'-'+ARM)
def read_index(store,layer):
    idx=store/(layer+'.json')
    checked(idx,PIN[layer]);m=load(idx)
    require(m['commit']==BASE and m['protocol']==PROTOCOL and m['experiment']==ID,'unexpected protocol')
    return m
def obj(root,item):
    source=item['source']
    if source=='@git':return None
    if source in PIN:return cat(root)/source/item['sha']
    return root/source
def verify(root,cross=False):
    store=cat(root);seen=set();items={}
    for layer in (['fresh','resume'] if cross else ['fresh']):
        m=read_index(store,layer)
        for k,v in m['files'].items():
            f=obj(root,v)
            if f and f not in seen:
                checked(f,v['sha']);seen.add(f)
            items[k]=v
    checked(store/'history-keys.zst',KEYS)
    return items
def unpack(root,kit,cross):
    store=cat(root)
    store.mkdir(parents=True,exist_ok=True)
    fd=lock(root/'stage0c/control.lock')
    try:
        for layer in (['fresh','resume'] if cross else ['fresh']):
            m=read_index(kit,layer);target=store/layer
            if target.exists():
                read_index(store,layer);continue
            archive=kit/(layer+'.tar.zst')
            checked(archive,m['archive'])
            required={v['sha']:v['bytes'] for v in m['files'].values() if v['source']==layer}
            with tempfile.TemporaryDirectory(dir=store) as td:
                to=Path(td)
                with subprocess.Popen(['zstd','-dcq',archive],stdout=subprocess.PIPE) as p:
                    with tarfile.open(fileobj=p.stdout,mode='r|',bufsize=1048576) as tar:
                        for member in tar:
                            require(member.isfile() and member.name in required and member.size==required.pop(member.name),'bad archive member')
                            f=to/member.name
                            with f.open('xb') as dest:shutil.copyfileobj(tar.extractfile(member),dest,2**20)
                            checked(f,member.name)
                    p.stdout.read()
                    require(p.wait()==0 and not required,'short archive')
                shutil.copyfile(kit/(layer+'.json'),store/(layer+'.json'))
                to.rename(target)
        checked(kit/'history-keys.zst',KEYS)
        if not (store/'history-keys.zst').exists():shutil.copyfile(kit/'history-keys.zst',store/'history-keys.zst')
        items=verify(root,cross)
        print('ISDPO_ASSETS_OK',len(items),flush=True)
    finally:os.close(fd)
def checkout(root,w,revision=BASE):
    m=read_index(cat(root),'fresh')
    pack=obj(root,m['files']['@git.pack']);checked(pack,m['files']['@git.pack']['sha'])
    w.mkdir(parents=True,exist_ok=False)
    git(w,'init','--quiet','--template=')
    git(w,'index-pack','--stdin',data=pack.read_bytes())
    (w/'.git/shallow').write_text(BASE+'\n')
    git(w,'update-ref','HEAD',BASE)
    git(w,'read-tree',BASE)
    git(w,'checkout-index','-a')
    if revision!=BASE:
        from research import apply_revision
        apply_revision(root,w,revision)
    require(git(w,'rev-parse','HEAD').decode().strip()==revision,'wrong checkout')
def make(root,tree,revision=BASE,cross=False,original=False,smoke=False):
    from isd_adapt import adapt
    require(not tree.exists() and (not cross or revision==BASE),'fresh directory or original resume revision required')
    m=read_index(cat(root),'fresh')
    items=verify(root,cross)
    x=xdir(tree);w=x/'worktree'
    checkout(root,w,revision)
    for k,v in items.items():
        if k.startswith('@runtime/') or k=='@git.pack':continue
        dest=tree/k
        require(not Path(k).is_absolute() and '..' not in Path(k).parts,'unsafe member')
        src=obj(root,v)
        if src is None:
            if revision==BASE:checked(dest,v['sha'])
            continue
        dest.parent.mkdir(exist_ok=True,parents=True)
        require(not dest.exists(),'duplicate target '+k)
        # Never expose a writable alias of a sealed file to a job.
        shutil.copyfile(src,dest)
        checked(dest,v['sha'])
    for rel in ['scratch','logs','checkpoints','eval','reward_cache','worktree/cache/eval','worktree/runs/train']:
        (x/rel).mkdir(exist_ok=True,parents=True)
    (tree/'runs/locks').mkdir(parents=True,exist_ok=True)
    (tree/'runs/locks/gpu.lock').touch()
    checked(x/'protocol.json',PROTOCOL)
    p=load(x/'protocol.json')
    def translate(f):
        path=Path(f)
        for old,new in [(Path(m['project']),tree),(Path(m['env']),root/'runtime/env')]:
            if path.is_relative_to(old):return new/path.relative_to(old)
        raise Blocked('unmapped frozen input')
    for f,h in p['external_pins'].items():checked(translate(f),h)
    for f,h in p['pins'].items():checked(x/f,h)
    for f,h in p['code'].items():
        if revision==BASE or not (w/f).is_relative_to(w/'src'):checked(w/f,h)
    for f,h in load(x/'reward_pin.json')['files'].items():checked(translate(f),h)
    require(len(p['external_pins'])==31 and len(p['pins'])==55 and len(p['code'])==66,'lock inventory mismatch')
    snap=load(root/'stage0c/private/models/location.json')
    if original:
        dump(w/'models/location.json',snap)
        return x
    adapt(root,tree,m,p,revision,snap,translate,smoke)
    files={k:sha(tree/k) for k in items if (tree/k).is_file() and (not k.startswith('@history/') or cross) and k in m['files']}
    for f in ['migration.json','target_helpers.py','reward-paths.json','history-keys.zst','nm_worker_target.py','worktree/models/location.json','protocol.json','preflight.json','worktree/src/kbat/stage0d_limited.py','worktree/src/kbat/stage0d_formal.py','worktree/configs/isdpo_research.json']:
        if (x/f).exists():files[str((x/f).relative_to(tree))]=sha(x/f)
    if cross:
        for k,v in read_index(cat(root),'resume')['files'].items():
            if obj(root,v):checked(tree/k,v['sha'])
    dump(tree/'inputs.lock',dict(files=files,revision=revision,smoke=smoke,tools=sha(HERE/'PACKAGE.sha256')))
    return x
def sealed(tree,revision,smoke=False,expected=None):
    x=xdir(tree);w=x/'worktree'
    if expected:checked(tree/'inputs.lock',expected)
    d=load(tree/'inputs.lock')
    require((d['revision'],d['smoke'],d['tools'])==(revision,smoke,sha(HERE/'PACKAGE.sha256')),'wrong job type, tools or commit')
    require(len(d['files'])>4000 and git(w,'rev-parse','HEAD').decode().strip()==revision and not git(w,'status','--porcelain'),'incomplete or dirty checkout')
    for k,h in d['files'].items():checked(tree/k,h)
    for home in (x,w/'src'):
        for f in (home.glob('*.py') if home==x else home.rglob('*.py')):
            require(str(f.relative_to(tree)) in d['files'],'unrecorded module '+str(f))
    return sha(tree/'inputs.lock')
def views(root,cross):
    for name in (['reference','lab'] if cross else ['reference']):
        path=cat(root)/name
        if not path.exists():make(root,path,cross=name=='lab')
        sealed(path,BASE)
def readcheck(root,tree,op='plan',smoke=False):
    clean=dict(PATH=str(root/'runtime/env/bin')+':/usr/bin:/bin',LANG='C.UTF-8',HOME='/nonexistent',TMPDIR=str(root/'tmp'),
        PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='',NVIDIA_VISIBLE_DEVICES='void',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',GIT_CONFIG_NOSYSTEM='1',GIT_OPTIONAL_LOCKS='0',TRANSFORMERS_OFFLINE='1',
        HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    return json.loads(subprocess.check_output([root/'runtime/env/bin/python','-IB',HERE/'isd_verify.py',op,tree,*(['--smoke'] if smoke else [])],
            cwd=xdir(tree),env=clean,timeout=3600))
def reference(root,cross=False):
    tree=cat(root)/('lab' if cross else 'reference')
    verify(root,cross);sealed(tree,BASE)
    if cross:
        for k,v in read_index(cat(root),'resume')['files'].items():
            if obj(root,v):checked(tree/k,v['sha'])
    return tree
if __name__=='__main__':
    os.umask(0o077)
    root,kit=map(lambda x:safe(Path(x)),sys.argv[1:3])
    (root/'stage0c').mkdir(exist_ok=True)
    from cpu_isolate import restrict
    restrict(root,HERE,root/'stage0c',extra=(kit,))
    unpack(root,kit,sys.argv[3]=='cross')
    private_view(root)
    views(root,sys.argv[3]=='cross')
    print('ISDPO_VIEW_OK')
