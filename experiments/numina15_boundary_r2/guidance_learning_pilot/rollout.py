import subprocess
from common import *
from reward import compute_score, PYTHON
from src.generation import StudentGenerator


def main():
    guidance = hints()
    engine = StudentGenerator(dict(path=CFG["model"], dtype="bfloat16", max_model_len=5120,
                                   tensor_parallel_size=1, gpu_memory_utilization=.85, seed=42),
                              {k: CFG[k] for k in ("temperature","top_p","top_k")})
    chunks = D / "rollout_parts"
    chunks.mkdir(exist_ok=True)
    all_rows = []
    try:
        for i, q in enumerate(questions()):
            path = chunks / f"{i:03}.jsonl"
            prompts = {c: engine.render(messages(q, c, guidance.get((q["id"], c)))) for c in CONDITIONS if c=="C0" or (q["id"],c) in guidance}
            assert max(map(engine.count_tokens, prompts.values())) + 4096 <= 5120
            keys = [(c,j,s) for c in prompts for j,s in enumerate(SEEDS)]
            if not path.exists():
                outputs = engine.generate([prompts[c] for c,j,s in keys], [s for c,j,s in keys], [4096]*len(keys))
                texts = [o["text"] for o in outputs]
                grades = compute_score(["numina15"]*len(keys), texts, [q["answer"]]*len(keys), [q]*len(keys))
                extracted = json.loads(subprocess.check_output([PYTHON,"-IB",str(D/"extract.py")],
                                                               input=json.dumps(texts), text=True))
                rows = []
                for (c,j,s),o,g,a in zip(keys, outputs, grades, extracted, strict=True):
                    assert (a is None) == (g["grade"] == "unparseable")
                    rows.append(dict(id=q["id"], condition=c, sample_index=j, seed=s, prompt=prompts[c],
                                     **{k:o[k] for k in ("text","token_ids","output_tokens","finish_reason")},
                                     extracted_answer=a, reward=g["score"], grade=g["grade"]))
                write(path,rows)
            rows = read(path)
            assert [(r["condition"],r["sample_index"],r["seed"]) for r in rows] == keys
            assert all(r["id"] == q["id"] and r["prompt"] == prompts[r["condition"]] and
                       0 < len(r["token_ids"]) == r["output_tokens"] <= 4096 and
                       r["finish_reason"] in ("stop","length") for r in rows)
            all_rows.extend(rows)
    finally:
        engine.close()
    write("rollouts.jsonl",all_rows)


if __name__ == "__main__":
    main()
