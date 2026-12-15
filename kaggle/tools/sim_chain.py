"""Run the v62 simulation shards one at a time on ditygr (user request 2026-10-18).

For each shard: push kaggle/v62-sim<k>; check the status every minute; a run still QUEUED after QUEUED_MAX_MIN is pushed
again (the new version cancels the queued one; up to QUEUED_TRIES); wait for COMPLETE; download rank_rows.parquet,
sim_truth.csv, sim_ranks.csv, run_manifest.json and the log to work/out_v62-sim<k>_v<version>; then the next shard.
Log: kaggle/sim_chain.log (the line 'RUNNING confirmed' marks a run that really started).

python kaggle/tools/sim_chain.py 1 2 3 4 5
"""
import datetime as dt
import os
import re
import subprocess
import sys
import time

ROOT = r'C:/Users/adity/Downloads/Enveda'
LOG = f'{ROOT}/kaggle/sim_chain.log'
QUEUED_MAX_MIN, QUEUED_TRIES, RUN_MAX_H = 8, 6, 10


def log(msg):
    line = f'{dt.datetime.now():%Y-%m-%d %H:%M:%S} {msg}'
    print(line, flush=True)
    open(LOG, 'a', encoding='utf-8').write(line + '\n')


def sh(args, timeout=900):
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        return (r.stdout + r.stderr).strip()
    except subprocess.TimeoutExpired:
        return 'TIMEOUT'


def push(k):
    for _ in range(30):                               # wait while both GPU sessions are busy
        out = sh(['kaggle', 'kernels', 'push', '-p', f'{ROOT}/kaggle/v62-sim{k}'])
        m = re.search(r'Kernel version (\d+) successfully pushed', out)
        if m:
            return int(m.group(1))
        log(f'sim{k}: push not accepted ({out[-150:]}); retry in 5 min')
        time.sleep(300)
    return None


def status(k):
    return sh(['kaggle', 'kernels', 'status', f'ditygr/casmi26-v62-sim{k}'], 120)


def run_shard(k):
    ver = push(k)
    if ver is None:
        log(f'sim{k}: could not push -> skipped'); return False
    log(f'sim{k}: pushed v{ver}')
    t_push, tries, confirmed = time.time(), 0, False
    t_end = time.time() + RUN_MAX_H * 3600
    while time.time() < t_end:
        time.sleep(60)
        s = status(k)
        if 'RUNNING' in s and not confirmed:
            confirmed = True; log(f'sim{k}: v{ver} RUNNING confirmed ({(time.time()-t_push)/60:.0f} min after push)')
        elif 'QUEUED' in s and not confirmed and time.time() - t_push > 60 * QUEUED_MAX_MIN:
            if tries >= QUEUED_TRIES:
                log(f'sim{k}: still QUEUED after {tries} re-pushes -> skipped'); return False
            tries += 1
            v2 = push(k)
            if v2:
                ver, t_push = v2, time.time(); log(f'sim{k}: stuck in QUEUED -> pushed again as v{ver} (try {tries})')
        elif 'COMPLETE' in s:
            out = f'{ROOT}/work/out_v62-sim{k}_v{ver}'
            os.makedirs(out, exist_ok=True)
            d = sh(['kaggle', 'kernels', 'output', f'ditygr/casmi26-v62-sim{k}', '-p', out, '--file-pattern',
                    r'(rank_rows\.parquet|sim_truth\.csv|sim_ranks\.csv|run_manifest\.json|\.log)$'], 1800)
            ok = os.path.exists(f'{out}/rank_rows.parquet')
            log(f'sim{k}: COMPLETE v{ver} | outputs {"downloaded" if ok else "MISSING: " + d[-150:]} -> {out}')
            return ok
        elif 'ERROR' in s or 'CANCEL' in s:
            log(f'sim{k}: v{ver} ended with {s[-60:]}'); return False
    log(f'sim{k}: no result within {RUN_MAX_H} h'); return False


if __name__ == '__main__':
    for k in [int(x) for x in sys.argv[1:]]:
        run_shard(k)
    log('sim chain finished')
