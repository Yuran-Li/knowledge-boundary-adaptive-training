from pathlib import Path
import json
import random

root = Path(__file__).resolve().parent
rows = [json.loads(line) for line in (root.parent / "manifests/training.jsonl").read_text().splitlines()]
pool = [r for r in rows if r["k8_correct"] == 0]
assert len(rows) == 2000 and len({r["id"] for r in pool}) == len(pool) == 500
sample = random.Random(42).sample(pool, 100)
(root / "sampled_questions.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sample))
