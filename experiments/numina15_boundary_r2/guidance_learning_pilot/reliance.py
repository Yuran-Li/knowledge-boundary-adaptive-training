import csv
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import *


@torch.inference_mode()
def sequence_logp(model, prompt, response):
    import torch.nn.functional as F
    tokens = torch.tensor([prompt + response], device=model.device)
    logits = model(tokens, use_cache=False).logits[0,len(prompt)-1:-1]
    total = 0.
    for block, target in zip(logits.split(128), tokens[0,len(prompt):].split(128), strict=True):
        total -= F.cross_entropy(block.float(), target, reduction="none").double().sum().item()
    return total


def main():
    guidance = hints()
    rows = read("rollouts.jsonl")
    assert len(rows) == (len(questions())+len(guidance))*8
    baseline = {r["id"]:r["prompt"] for r in rows if r["condition"] == "C0"}
    tokenizer = AutoTokenizer.from_pretrained(CFG["model"], local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(CFG["model"], torch_dtype=torch.bfloat16,
                                                  local_files_only=True).to("cuda").eval()
    fields = "id condition sample_index output_tokens finish_reason guided_logp unguided_logp guided_nll unguided_nll logp_difference reliance".split()
    tmp = D/"trajectory_reliance.partial"
    with tmp.open("w") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            if r["condition"] == "C0" or r["reward"] != 1:
                continue
            y = r["token_ids"]
            g,u = [sequence_logp(model, tokenizer.encode(p,add_special_tokens=False), y)
                   for p in (r["prompt"], baseline[r["id"]])]
            diff = g-u
            w.writerow(dict(**{k:r[k] for k in fields[:5]}, guided_logp=g,unguided_logp=u,
                       guided_nll=-g/len(y),unguided_nll=-u/len(y),logp_difference=diff,reliance=diff/len(y)))
    tmp.replace(D/"trajectory_reliance.csv")


if __name__ == "__main__":
    main()
