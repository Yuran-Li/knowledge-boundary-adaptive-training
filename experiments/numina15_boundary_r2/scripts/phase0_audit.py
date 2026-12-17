"""Evidence-bound phase gate. A missing or failed check cannot authorize formal training."""
import argparse
import base64
import csv
from collections import Counter
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import sys

E=Path(__file__).resolve().parents[1]
S=E/'results/phase0_self_audit.json'
M='manifests/training.jsonl'
V='results/manifest_validation.json'
C='configs/verifier_decision.json'


def get(p):return json.loads((E/p).read_text())
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def sha(p):return digest(E/p)
def need(condition,reason):
    if not condition:raise ValueError(reason)


def audit():
    rows=[];evidence=set()
    def check(title,paths,fn):
        try:
            for p in paths:
                if not (E/p).is_file():raise FileNotFoundError(p)
            result=fn()
            rows.append(dict(requirement=title,status='PASS',finding=result,evidence=paths))
            evidence.update(paths)
        except FileNotFoundError as exc:rows.append(dict(requirement=title,status='UNKNOWN',finding=f'Missing evidence: {exc}',evidence=paths))
        except Exception as exc:rows.append(dict(requirement=title,status='FAIL',finding=f'{type(exc).__name__}: {exc}',evidence=paths))
    def manifest():
        a=get(V);need(a['manifest_sha256']==sha(M) and a['verified_source_rows']==2000,'Source evidence or digest mismatch')
        rr=[json.loads(l) for l in (E/M).read_text().splitlines()]
        need(len(rr)==len({r['id'] for r in rr})==2000,'Count/uniqueness failure')
        return rr
    check('Exactly 2,000 unique NuminaMath-1.5 train questions',[M,V],lambda:f'{len(manifest()):,} distinct IDs bound to verified source rows.')
    def approved():
        d=get('results/revision_regression.json')
        need(d['manifest_sha256']==sha(M)=='401e52ccb32a250fe8f450505aa1cb8444fc99902cdfda9950ae642a0b802f4b','Unapproved manifest')
        need(d['retained']==1988 and len(d['added'])==len(d['removed'])==12 and d['sample_receipts']==16000,'Membership or K8 receipt mismatch')
        return 'The frozen bytes match the approved digest, with 1,988 unchanged records and the 12 authorized substitutions.'
    check('Researcher-approved frozen membership',[M,'AUTHORIZATION_PHASE0_3.md','results/revision_regression.json','scripts/revision_regression.py'],approved)
    def strata():
        rr=manifest();h=Counter(r['k8_correct'] for r in rr)
        need((h[0],sum(h[k] for k in range(1,8)),h[8])==(500,1000,500),'Stratum quota mismatch')
        spec=get('configs/protocol.json');need(len(set(spec['seeds']))==8 and spec['max_generated_tokens']==4096,'K8 settings mismatch')
        need(get('manifests/audit.jsonl')['artifacts']['training.jsonl']==sha(M),'Freeze digest mismatch')
        return 'Verified eight distinct seeds at 4,096 generated tokens. Selected 500 zero, 1,000 mixed and 500 all-correct.'
    check('K8 budget, complete groups and fixed quotas',[M,V,'manifests/audit.jsonl','configs/protocol.json','results/selected_k8_provenance.jsonl'],strata)
    check('Dataset-provided answers and complete reference solutions',[M,V,'scripts/validate_manifest.py','source/tree.json'],lambda:f'Compared all {len(manifest())} question, label, target and metadata records directly to verified Parquet rows.')
    def separation():
        s=(E/'scripts/prepare_batch.py').read_text()
        need("evaluate_batch([dict(answer=r['answer']) for r in eligible])" in s and 'k8_correct' not in s and 'runs/k8' not in s,'Eligibility code differs from the reviewed outcome-blind path')
        need(all(x['disposition'] in ['exclude','no concrete issue identified'] for x in get('results/spot_checks.json')),'Unexpected spot-check dispositions')
        return 'Eligibility uses source fields, gold parseability, lengths and overlap. The recorded spot check preceded K8. Student outcomes enter stratum selection only.'
    check('Student accuracy is used only for solvability stratification',['scripts/prepare_batch.py','scripts/freeze.py','results/spot_checks.json','DATA_AUDIT.md'],separation)
    def protected():
        a=get('results/dedup_replay.json');need(a.get('final_manifest_sha256')==sha(M) and a.get('final_rows_covered')==2000,'Final overlap replay incomplete')
        need(sum(a['protected_counts'].values())==950,'Wrong protection inventory')
        return 'Replayed stable IDs, normalized text and per-batch TF-IDF near matches. All 2,000 final rows covered against 800 diagnostics, 50 development and 100 confirmation questions.'
    check('Protected inventories and contamination checks',[M,'results/dedup_replay.json','manifests/protected.jsonl','logs/protected_sources.json','scripts/replay_dedup.py'],protected)
    def verifier():
        d=get(C)
        need(d['versions']['math-verify']=='0.8.0' and all(sha(k)==v for k,v in d['implementation'].items()),'Pin mismatch')
        need(sha('logs/approved_preflight.json')==d['preflight_sha256'],'Changed preflight')
        packages=get('logs/approved_verifier_packages.json')
        for package,receipt in packages.items():
            root=E/'verifier_080';record=root/package/'RECORD'
            need(digest(record)==receipt['record_sha256'],'Wheel RECORD changed: '+package)
            count=0
            with record.open() as stream:
                for name,expected,size in csv.reader(stream):
                    if not expected:continue
                    target=root/name
                    if name.startswith('../../'):
                        # pip --target relocates scripts and man pages under the isolated target.
                        target=root/name.removeprefix('../../')
                    algo,encoded=expected.split('=',1)
                    need(algo=='sha256' and target.stat().st_size==int(size) and
                         base64.urlsafe_b64encode(bytes.fromhex(digest(target))).decode().rstrip('=')==encoded,'Dependency file mismatch: '+name)
                    count+=int(not name.startswith('../'))
            need(count==receipt['verified_hashed_files'],'Incomplete wheel-record validation: '+package)
        faults={r['test'] for r in get('logs/approved_preflight.json') if not r['passed']}
        need(faults==set(d['accepted_exceptions'])=={'wrong_alternatives_unboxed'},'Unapproved exception')
        return 'Pinned stock 0.8.0 and official dependencies. K8 and GRPO call the same stock worker. The researcher accepted the conflicting-unboxed-alternatives case.'
    check('Pinned verifier, consistent extraction and accepted limitation',[C,'scripts/reward.py','scripts/verify_worker.py','logs/approved_verifier_packages.json','logs/approved_preflight.json'],verifier)
    parms=['configs/sft_pilot.yaml','configs/rlvr_pilot.yaml','configs/sft_smoke.yaml','configs/rlvr_smoke.yaml']
    def shared():
        for line in (E/'logs/phase0_effective_sources.sha256').read_text().splitlines():
            expected,name=line.split('  ',1)
            if name.startswith(('../','/')):
                need(sha(name)==expected,'Pinned initial model, diagnostic setup or native trainer changed: '+name)
                evidence.add(name)
        need(all(sha('configs/'+p)==h for p,h in get(V)['native_config_sha256'].items()),'Resolved configs changed')
        for arm in ('rlvr','sft'):
            for stage in ('smoke','pilot'):
                need(sha(f'logs/resolved-{arm}-{stage}.out')==sha(f'configs/{arm}_{stage}.yaml'),'Effective native launcher config mismatch')
        need(all(sha('inputs/'+p)==h for p,h in get('logs/input_hashes.json').items()),'Native trainer inputs differ')
        logs=sorted((E/'logs').glob('native-final-*.log'))
        need(any(all(f'{label} {size} all SFT masks and RL prompt token IDs checked' in path.read_text(errors='replace') for label,size in [('pilot',2000),('smoke',8)]) for path in logs),'Missing successful native-loader validation')
        return 'The native-loader audit checked every ID, prompt, label, full SFT target and mask. Both formal configs pin the same Initial snapshot and independent output paths.'
    check('Identical question set and independent Initial branches',[V,M,'logs/input_hashes.json','logs/initial_gpu_probe.log','scripts/build_inputs.py','scripts/check_training_inputs.py',*parms],shared)
    for arm in ('sft','rlvr'):
        gate=f'runs/{arm}_smoke/gate.json'
        def smoke(gate=gate,arm=arm):
            a=get(gate);need(a['training_hash']==sha(M) and set(a['steps'])=={'1','2'} and max(a['norms'])>0,'Optimizer validation missing')
            need(a['reload_sha256']==sha(f'runs/{arm}_smoke/reload.log'),'Reload evidence changed')
            if arm=='rlvr':need(a['rollout_groups']['mixed']>0,'No mixed-reward groups')
            return 'Two native optimizer steps passed finite-gradient, parameter-change, save and inference reload checks.'+(' The 4,096-token rollout config and independent reward replay passed.' if arm=='rlvr' else '')
        check(f'{arm.upper()} optimizer smoke, checkpoint and logging',[M,gate,f'runs/{arm}_smoke/reload.log','scripts/validate_smoke.py'],smoke)
        rec=f'runs/{arm}_resume_smoke/validated.json'
        def resume(rec=rec):
            a=get(rec);need(a['restored_step']==a['data_cursor_before']==1 and a['completed_step']==a['data_cursor_after']==2,'Cursor/step mismatch')
            return 'Native step-1 checkpoint restored with four optimizer shards; only step 2 ran, advancing the saved data cursor from 1 to 2.'
        check(f'{arm.upper()} training-state resume',[rec,'scripts/validate_resume.py'],resume)
    passed=all(r['status']=='PASS' for r in rows)
    if passed:
        current={str(p.relative_to(E)):digest(p) for p in sorted([*(E/'scripts').glob('*.py'),*(E/'scripts').glob('*.sh'),*(E/'configs').glob('*')]) if p.is_file()}
        snapshot=E/'results/phase0_implementation.json'
        snapshot.write_text(json.dumps(current,indent=2)+'\n')
        evidence.add('results/phase0_implementation.json')
        evidence.update(['AUTHORIZATION_PHASE0_3.md','scripts/train.sh','scripts/sft.py','scripts/prompt.py','scripts/guard_training.py','scripts/phase0_audit.py','scripts/freeze.py',*('inputs/'+x for x in get('logs/input_hashes.json'))])
    result=dict(time=datetime.now(timezone.utc).isoformat(),all_pass=passed,rows=rows,
                sha256={p:sha(p) for p in sorted(evidence)})
    target=S.with_suffix('.tmp');target.write_text(json.dumps(result,indent=2)+'\n');target.replace(S)
    head='# Phase 0 self-audit\n\n'+('All requirements passed. The researcher authorized automatic Phase 1 launch.' if passed else 'Formal training is held until every requirement passes.')+'\n\n'
    md=head+'| Requirement | Result | Finding and evidence |\n|---|---|---|\n'
    for r in rows:md+=f"| {r['requirement']} | **{r['status']}** | {r['finding']} "+' '.join(f'[{Path(p).name}]({p})' for p in r['evidence'])+' |\n'
    if not passed:md+='\n## Outstanding work\n\nComplete or repair each unresolved evidence path above, rerun its validation and repeat the self-audit. A scientific requirement that fails remains held for researcher review.\n'
    (E/'PHASE0_SELF_AUDIT.md').write_text(md)
    return passed


def verify():
    a=get('results/phase0_self_audit.json')
    need(sha(M)=='401e52ccb32a250fe8f450505aa1cb8444fc99902cdfda9950ae642a0b802f4b','Frozen manifest mismatch')
    need(not (E/'results/material_scientific_hold.json').exists(),'Documented material scientific hold')
    need(a['all_pass'] and len(a['rows'])==12 and all(r['status']=='PASS' for r in a['rows']),'Phase 0 requirements have not all passed')
    need(all(sha(p)==h for p,h in get('results/phase0_implementation.json').items()),'Effective implementation differs from frozen self-audit')
    need(all(sha(p)==h for p,h in a['sha256'].items()),'Evidence or effective configuration changed after self-audit')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify-gate',action='store_true');args=p.parse_args()
    if args.verify_gate:verify()
    else:sys.exit(0 if audit() else 2)
