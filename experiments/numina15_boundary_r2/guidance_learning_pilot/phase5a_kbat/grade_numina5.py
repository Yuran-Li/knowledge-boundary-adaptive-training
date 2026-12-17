"""Capture the stock verifier's extracted prediction during its own evaluation."""
import json
from pathlib import Path
import sys
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
import verify_worker as grader
from math_verify.errors import TimeoutException

def score(item):
    original=grader.parse
    def capture(text, **options):
        result=original(text,**options)
        if options['extraction_config'] is grader.PRED:
            parsed.append(str(result[0]) if result else None)
        return result
    for attempt in range(2):
        parsed=[]
        try:
            with patch.object(grader,'parse',capture):
                grade=grader.evaluate(item)
            assert grade['score'] in (0,1) and len(parsed)==1
            break
        except TimeoutException:
            if attempt==1:grade=dict(score=None,grade='grading_failure')
    return dict(reward=grade['score'],grade=grade['grade'],extracted_answer=parsed[0] if parsed else None,
                parseable=bool(parsed[0] is not None) if parsed else None)
if __name__=='__main__':
    json.dump([score(item) for item in json.load(sys.stdin)],sys.stdout,allow_nan=False)
