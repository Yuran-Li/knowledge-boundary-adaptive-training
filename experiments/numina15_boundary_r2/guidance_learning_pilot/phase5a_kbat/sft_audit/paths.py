import os as _kbat_os
from pathlib import Path
import json
import pandas as pd
A=Path(__file__).resolve().parent
D=A.parent
P=D.parent
E=P.parent
P2=P/'phase2_learning_comparison_461'
P4=P/'phase4a_supervision_predictability'
CURE=Path(_kbat_os.environ['KBAT_CURE_ROOT'])
MODEL=json.loads((P2/'experiment_config.yaml').read_text())['model']
def js(p):return json.loads(p.read_text())
def lines(p):
    with p.open() as f:
        for l in f:yield json.loads(l)
def put(name,rows):pd.DataFrame(rows).to_csv(A/name,index=False)
def reg(r):return 'Zero' if r['k8_correct']==0 else 'All-correct' if r['k8_correct']==8 else 'Mixed'
