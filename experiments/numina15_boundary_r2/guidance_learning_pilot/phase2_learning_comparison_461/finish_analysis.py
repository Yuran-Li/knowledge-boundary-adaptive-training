"""Grade training draws for diagnostics and assemble the report once all endpoints are present."""
import time
import fcntl
from concurrent.futures import ThreadPoolExecutor
from grade import numina
from evaluate import chunks,sets
from settings import ARMS,OUT,rows,dump,json
def main():
    byid={r['id']:r for r in rows()}
    tasks=[(OUT/arm/f'step-{i:03d}.json',OUT/arm/f'diagnostic-{i:03d}.json') for arm in ARMS[:2] for i in range(1,117)]
    endpoints=[p.with_suffix('.grades') for _,_,_,p in chunks(sets())]
    def grade(task):
        src,dest=task
        rec=json.loads(src.read_text())['records']
        dump(dest,numina(rec,byid))
    while True:
        pending=[t for t in tasks if not t[1].is_file()]
        ready=[t for t in pending if t[0].is_file()]
        if ready:
            with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(grade,ready))
        elif not pending and all(p.is_file() for p in endpoints):break
        else:time.sleep(20)
    from analyze import main as analyze
    analyze()
if __name__=='__main__':
    with (OUT/'report.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);main()
