"""Reuse the repository's closed-box extraction and unsupervised answer equivalence clustering."""
import os as _kbat_os
from data import *
import ast
from concurrent.futures import ThreadPoolExecutor
from src.graders.math_grade import _WORKER,cluster_answer_equivalence
# Load the existing span extractor alone, without running the embedded worker's main.
fn=next(n for n in ast.parse(_WORKER).body if isinstance(n,ast.FunctionDef) and n.name=='_last_boxed')
ns={};exec(compile(ast.Module(body=[fn],type_ignores=[]),'existing_math_grade','exec'),ns)
def one(path):
    out=OUT/'cache'/('equivalence_'+path.stem+'.json')
    if out.exists():return
    grouped=collections.defaultdict(list)
    for r,g in zip(rows(path),rows(path.with_suffix('.grades')),strict=True):
        grouped[r['id']].append(ns['_last_boxed'](r['text'])[0] if g['parseable'] else None)
    cfg=dict(math_verify_python=_kbat_os.environ['KBAT_VERIFY_PYTHON'],parsing_timeout=5,verify_timeout=5)
    items=[dict(problem_id=k,answers=v) for k,v in grouped.items()]
    try:
        result=cluster_answer_equivalence(items,cfg)
    except RuntimeError as exc:
        if 'timeout' not in str(exc).lower():raise
        result=[]
        for item in items:
            try:result.extend(cluster_answer_equivalence([item],cfg))
            except RuntimeError as single:
                if 'timeout' not in str(single).lower():raise
                result.append(dict(problem_id=item['problem_id'],ids=[None]*len(item['answers']),status='equivalence_timeout',
                                   failures=[str(single)],n_parsed=0))
    assert set(grouped)=={r['problem_id'] for r in result}
    write_json(out,result)
if __name__=='__main__':
    with ThreadPoolExecutor(4) as pool:list(pool.map(one,chunks()))
