from settings import *
from evaluate import sets,chunks,claim
from dynamic_k8 import grade_attempts
from reward import PYTHON
from src.recovery_matrix.math_regrade import load_regrade_golds,regrade_batches
from concurrent.futures import ThreadPoolExecutor
import subprocess
import time
from functools import lru_cache

@lru_cache
def omni_golds():
    return load_regrade_golds()
def numina(rr,byid):
    gs=grade_attempts(rr,[dict(answer=byid[r['id']]['reference_answer']) for r in rr],OUT/'logs/numina-grading-errors.jsonl')
    extracted=json.loads(subprocess.check_output([PYTHON,'-IB',str(PILOT/'extract.py')],input=json.dumps([r['text'] for r in rr]),text=True))
    return [dict(grade=g['grade'],reward=g['score'],extracted_answer=a,parseable=a is not None) for g,a in zip(gs,extracted,strict=True)]
def omni(rr):
    config=json.loads((ROOT/'results/section1_omni_math_test_confirmation_v1/k32_v1/runtime_config.json').read_text())['grader_config']
    batch=[dict(problem_id=r['id'],raw_generation=r['text'],finish_reason=r['finish_reason']) for r in rr]
    # The frozen subprocess has a batch timeout. Use the historical 16-draw grading batch.
    groups=[batch[i:i+16] for i in range(0,len(rr),16)]
    result=[]
    for _,gs in regrade_batches(groups,omni_golds(),config):
        for g in gs:
            val=g['is_correct']
            result.append(dict(grade=g['grading_status'],reward=float(val) if val is not None else None,
                            extracted_answer=g['extracted_output'],parseable=g['grading_details']['pred_parsed'],details=g['grading_details']))
    return result
def main():
    data=sets();source={r['id']:r for r in data['numina']}
    jobs=[(dataset,path,path.with_suffix('.grades')) for _,dataset,_,path in chunks(data)]
    def one(arg):
        ds,path,out=arg
        with claim(out.parent/(out.stem+'-grade.guard')) as granted:
            if not granted or out.exists():return
            rr=loadrows(path)
            grades=numina(rr,source) if ds=='numina' else omni(rr)
            jsonl(out,[dict(id=r['id'],sample_index=r['sample_index'],**g) for r,g in zip(rr,grades,strict=True)])
    while True:
        pending=[j for j in jobs if not j[2].exists()]
        if not pending:break
        ready=[j for j in pending if j[1].exists()]
        if not ready:time.sleep(15);continue
        with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(one,ready))
if __name__=='__main__':main()
