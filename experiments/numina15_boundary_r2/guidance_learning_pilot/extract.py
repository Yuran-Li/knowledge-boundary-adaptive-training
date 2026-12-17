"""Use the pinned verifier's extraction config and serialize its parsed prediction."""
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import verify_worker as grader
items = json.load(sys.stdin)
answers = []
for item in items:
    preds = grader.parse(item, extraction_config=grader.PRED, **grader.OPTIONS)
    answers.append(str(preds[0]) if preds else None)
json.dump(answers, sys.stdout)
