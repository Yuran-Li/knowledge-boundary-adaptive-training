"""Exercise the actual callback, including false-positive and false-negative controls."""
import json
from reward import compute_score, evaluate_batch

CASES = [
    ("correct", "2", r"The answer is \boxed{2}.", 1),
    ("wrong", "2", r"The answer is \boxed{3}.", 0),
    ("equivalent", "0.5", r"\boxed{\frac{2}{4}}", 1),
    ("wrong_fraction", "0.5", r"\boxed{\frac{1}{4}}", 0),
    ("equivalent_algebra", "2x+2", r"\boxed{2(x+1)}", 1),
    ("wrong_algebra", "2x+2", r"\boxed{2(x-1)}", 0),
    ("capped_correct_simulation", "2", r"\boxed{2}. I can also", 1),
    ("malformed_box", "2", r"\boxed{2", 0),
    ("work_only", "2", r"I considered $2$ and could not finish.", 0),
    ("unsupported_output", "2", "I cannot tell.", 0),
    ("percentage_fraction", "0.25", r"\boxed{25\%}", 1),
    ("percentage_wrong", "25", r"\boxed{25\%}", 0),
    ("wrong_alternatives_boxed", "2", r"\boxed{2\text{ or }3}", 0),
    ("wrong_alternatives_unboxed", "2", "The answer is 2 or 3.", 0),
    ("revised_final_answer", "2", r"\boxed{2} was wrong. The final answer is 3.", 0),
]
answers = [x[1] for x in CASES]
outputs = [x[2] for x in CASES]
ids = [dict(id=x[0]) for x in CASES]
scores = compute_score(["numina15"] * len(ids), outputs, answers, ids)
grades = evaluate_batch([dict(answer=a, text=t) for a, t in zip(answers, outputs)])
for callback, raw in zip(scores, grades, strict=True):
    assert callback["grade"] == raw["grade"] and callback["score"] == raw["score"]
rows = [dict(test=name, answer=g, output=o, expected=ex, **score, passed=score["score"]==ex)
        for (name,g,o,ex), score in zip(CASES,scores,strict=True)]
assert evaluate_batch([dict(answer="")])[0]["grade"] == "unsupported_gold"
print(json.dumps(rows, indent=2))
raise SystemExit(int(any(not x["passed"] for x in rows)))
