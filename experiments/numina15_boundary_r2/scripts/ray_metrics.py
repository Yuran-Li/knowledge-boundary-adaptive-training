"""Retain the full console metric lines from this run's local Ray TaskRunner."""
import os as _kbat_os
from pathlib import Path
import re

def capture(run):
    root=Path(_kbat_os.environ['KBAT_TMP'] + '/ray')
    receipts=[]
    for log in sorted(run.glob('run-*.log')):
        text=log.read_text(errors='replace')
        pids=set(re.findall(r'TaskRunner pid=(\d+)',text))
        for pid in pids:
            for source in sorted(root.glob(f'session_20*/logs/worker-*-{pid}.out')):
                raw=source.read_text(errors='replace')
                if str(run/'checkpoints') not in raw:continue
                lines=[line for line in raw.splitlines() if re.match(r'^step:\d+ - ',line)]
                if not lines:continue
                target=run/f'metrics-{log.stem}-{pid}.log'
                target.write_text('# '+str(source)+'\n'+'\n'.join(lines)+'\n')
                receipts.append(target)
    return receipts
