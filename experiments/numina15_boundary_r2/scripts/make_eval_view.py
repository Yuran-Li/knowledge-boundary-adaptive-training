"""Pair trained tensors with the exact original inference config/tokenizer; preserve native exports."""
import argparse
import json
from pathlib import Path
from transformers import AutoConfig, AutoTokenizer

exp=Path(__file__).resolve().parents[1]
repo=exp.parents[1]
def make(merged,view):
    runtime=json.loads((repo/'results/section1_omni_math_test_confirmation_v1/k32_v1/runtime_config.json').read_text())
    base=Path(runtime['model']['path'])
    a=AutoConfig.from_pretrained(base,local_files_only=True).to_dict()
    b=AutoConfig.from_pretrained(merged,local_files_only=True).to_dict()
    differences={k:[a.get(k),b.get(k)] for k in a.keys()|b.keys() if a.get(k)!=b.get(k)}
    allowed={'_name_or_path','transformers_version','bos_token_id','pad_token_id','_commit_hash'}
    assert differences.keys()<=allowed,differences
    original=AutoTokenizer.from_pretrained(base,local_files_only=True)
    post=AutoTokenizer.from_pretrained(merged,local_files_only=True)
    assert original.chat_template==post.chat_template and original.get_vocab()==post.get_vocab()
    assert (original.eos_token_id,original.pad_token_id)==(post.eos_token_id,post.pad_token_id)
    view.mkdir(parents=True,exist_ok=True)
    files=[p for p in base.iterdir() if p.name in {'config.json','generation_config.json','tokenizer.json','tokenizer_config.json',
           'added_tokens.json','merges.txt','vocab.json','special_tokens_map.json','chat_template.jinja','tokenizer.model'}]
    weights=list(merged.glob('*.safetensors'))
    assert weights
    idx=merged/'model.safetensors.index.json'
    if idx.exists():
        mapping=json.loads(idx.read_text())['weight_map']
        assert set(mapping.values())=={p.name for p in weights}
        weights.append(idx)
    for p in files+weights:
        dest=view/p.name
        if dest.is_symlink():assert dest.resolve()==p.resolve()
        else:dest.symlink_to(p.resolve())
    aligned=AutoTokenizer.from_pretrained(view,local_files_only=True)
    assert aligned.get_vocab()==original.get_vocab() and aligned.all_special_ids==original.all_special_ids
    assert aligned.chat_template==original.chat_template
    report=dict(initial=str(base),trained_tensors=str(merged),view_matches_initial_vocab_template_and_special_ids=True,
                native_special_ids=post.all_special_ids,initial_special_ids=original.all_special_ids,
                native_config_differences=differences,view_links={p.name:str(p.resolve()) for p in files+weights})
    (view/'inference_provenance.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('merged',type=Path);parser.add_argument('view',type=Path);args=parser.parse_args()
    make(args.merged.resolve(),args.view.resolve())
