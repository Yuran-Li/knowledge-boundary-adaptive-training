"""Isolated pinned Numina parser. Reuse Phase 4A union-find and symmetric comparison on parser-native objects."""
import ast,json,sys,hashlib
from pathlib import Path
W=Path(__file__).resolve().parent
sys.path.insert(0,str(W.parents[1]/'scripts'))
import verify_worker as stock
from math_verify.errors import TimeoutException
src=(W.parents[3]/'src/graders/math_grade.py').read_text()
worker=next(ast.literal_eval(n.value) for n in ast.parse(src).body if isinstance(n,ast.Assign) and n.targets[0].id=='_WORKER')
ns={'verify':stock.verify,'_parse_boxed':lambda key,t:(objects[int(key)],None)}
fns=[n for n in ast.parse(worker).body if isinstance(n,ast.FunctionDef) and n.name in ('_cluster','_equivalent','_last_boxed')]
exec(compile(ast.Module(body=fns,type_ignores=[]),'phase4a_cluster','exec'),ns)
def cluster(idx):
    # Deduplicate exactly identical serialized expressions before expensive comparisons.
    avail={};keys=[]
    for i in idx:
        k=repr(objects[i]) if objects[i] is not None else None
        if k is not None:avail.setdefault(k,i)
        keys.append(k)
    try:
        res=ns['_cluster']([str(i) for i in avail.values()],5,5)
        out=dict(zip(avail,res['ids'],strict=True))
        return [out.get(k) for k in keys]
    except TimeoutException:return None
for line in sys.stdin:
    row=json.loads(line);items=row['items'];objects=[];raw=[];box=[];status=[]
    for j,o in enumerate(items):
        span,flag=ns['_last_boxed'](o['text']);box.append(span)
        e=None;note='unparseable'
        if o['parsed']:
            try:
                ps=stock.parse(o['text'],extraction_config=stock.PRED,**stock.OPTIONS)
                e=ps[0] if ps else None;note='parsed' if e is not None else 'extraction_missing'
            except TimeoutException:note='timeout'
        val=str(e) if e is not None else None
        if 'raw' in o and val!=o['raw']:note='different_serialization' if val is not None else note
        raw.append(o.get('raw',val));objects.append(e);status.append(note)
    # I,R1,H are ordered by sampling seed. Never use a future response to join two I answers for H1 or M1.
    wrong=[o['reward']==0 for o in items]
    def labels(ix):
        ss=[j for j in ix if wrong[j]]
        z=cluster(ss)
        if z is None:return None
        d=dict(zip(ss,z));return [d.get(i) for i in ix]
    print(json.dumps(dict(id=row['id'],raw=raw,boxed=box,status=status,I=labels(range(8)),R=labels(range(8,16)),IR=labels(range(16)),IH=labels([*range(8),*range(16,24)]),R_all=cluster(range(8,16)))),flush=True)
