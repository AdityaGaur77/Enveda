"""Experiment queue: commit kernels (max 2 GPU sessions at once) and submit them (max 5 per UTC day).

Queue file kaggle/queue.json: list of items
  {"name": "e4-poolch05", "base": "v32", "set": {"POOLCH_BETA": 0.5}, "submit": true, "msg": "...", "state": "new"}
states: new -> pushed -> committed -> submitted (or failed). Items already built/pushed by hand can start at "pushed"
(the runner then only waits for the commit and submits). Edit the file to add items; the runner re-reads it each loop.
usage: python queue_runner.py [max_minutes]
"""
import datetime as dt
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
KAGGLE = os.path.dirname(HERE)
QUEUE = os.path.join(KAGGLE, 'queue.json')
LOG = os.path.join(KAGGLE, 'queue.log')
COMP = 'enveda-CASMI26-molecule-id-mass-spectra'
MAX_RUNNING, MAX_PER_DAY = 2, 5
QUEUED_MAX_MIN, QUEUED_TRIES = 8, 6     # a push stuck in QUEUED this long is pushed again (a new version cancels it)


def log(msg):
    line = f'{dt.datetime.now():%Y-%m-%d %H:%M:%S} {msg}'
    print(line, flush=True)
    open(LOG, 'a', encoding='utf-8').write(line + '\n')


def sh(args, timeout=600):
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return 'TIMEOUT'
    return (r.stdout + r.stderr).strip()


def list_submissions():
    """Raw submission table, or None when the call failed (network error, timeout)."""
    out = sh(['kaggle', 'competitions', 'submissions', '-c', COMP])
    return out if 'fileName' in out else None


def load():
    return json.load(open(QUEUE, encoding='utf-8'))


def save(q):
    tmp = QUEUE + '.tmp'
    json.dump(q, open(tmp, 'w', encoding='utf-8'), indent=1)
    os.replace(tmp, QUEUE)


def status(name):
    return sh(['kaggle', 'kernels', 'status', f'ditygr/casmi26-{name}'])


def submissions_today():
    """Submissions made today (UTC), or None when the list could not be read."""
    out = list_submissions()
    if out is None:
        return None
    today = dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d')
    return sum(1 for line in out.splitlines() if f' {today} ' in f' {line} ')


def verify(it):
    """True if the commit's run_manifest.json shows a GPU and no engine errors; False if not; None if unavailable."""
    out = os.path.join(os.path.dirname(KAGGLE), 'work', f"out_{it['name']}_v{it.get('version', 1)}")
    os.makedirs(out, exist_ok=True)
    man = os.path.join(out, 'run_manifest.json')
    if not os.path.exists(man):
        sh(['kaggle', 'kernels', 'output', f"ditygr/casmi26-{it['name']}", '-p', out,
            '--file-pattern', r'(run_manifest\.json|\.log)$'])
    if not os.path.exists(man):
        return None
    try:
        m = json.load(open(man))
    except ValueError:                            # Kaggle sometimes serves an HTML error page (502) as the file:
        os.remove(man)                            # drop it so the next loop downloads it again
        log(f"{it['name']}: run_manifest.json was not JSON (server error page) -> re-download next loop")
        return None
    log(f"{it['name']}: manifest gpu={m.get('gpu')} errors={m.get('n_errors')} secs={m.get('secs')}")
    failed = []                                   # a stage that fell back silently must not reach a submission
    for f in os.listdir(out):
        if f.endswith('.log'):
            txt = open(os.path.join(out, f), encoding='utf-8', errors='replace').read()
            failed += [k for k in ('ENGINE FAILED', 'PUBCHEM CHANNEL FAILED', 'ICE FAILED', 'GL FAILED',
                                   'POOL CHANNEL FAILED', 'rerank failed', 'Traceback (most recent call last)',
                                   'GL_ENS failed', 'GL_BLIND failed', 'MIST FAILED', 'NEWRK failed', 'ENG2B FAILED', 'CL1 FAILED',
                                   'PubChemLite CC0 skipped', '"status": "fallback"', 'P464 GL_ENS FAILED', 'P464 NEURAL FAILED', 'P464 PHYSICAL FAILED',
                                   'NN2 model failed', 'NN2 models found 0', 'Neural scorer failed')     # v58/v59/v60 fallbacks (guarded blocks)
                       if k in txt]
    if failed:
        log(f"{it['name']}: commit log shows failed stages {sorted(set(failed))}")
    return bool(m.get('gpu')) and not m.get('n_errors') and not failed


def main(max_minutes):
    t_end = time.time() + 60 * max_minutes
    while time.time() < t_end:
        try:
            if step():
                return
        except Exception as e:                    # network hiccups must not kill the runner
            log(f'loop error (continuing): {e!r}'[:300])
        time.sleep(120)


def make_args(it):
    if it.get('cmd'):                             # custom builder, e.g. ["kaggle/tools/make_midx.py", name, "--push"]
        return [sys.executable] + [os.path.join(os.path.dirname(KAGGLE), it['cmd'][0])] + it['cmd'][1:]
    args =[sys.executable, os.path.join(HERE, 'make_exp.py'), it['name'], '--base', it['base'], '--push']
    return args + [f'{k}={v!r}' for k, v in it.get('set', {}).items()]


def step():
    """One pass over the queue. Returns True when nothing is left to do."""
    if True:
        q = load()
        changed = False
        for it in q:
            if it['state'] == 'pushed':
                s = status(it['name'])
                if 'COMPLETE' in s:
                    it['state'] = 'committed'; changed = True; log(f"{it['name']}: commit complete")
                elif 'ERROR' in s or 'CANCEL' in s:
                    it['state'] = 'failed'; changed = True; log(f"{it['name']}: commit FAILED: {s}")
                elif 'QUEUED' in s and time.time() - it.get('pushed_at', time.time()) > 60 * QUEUED_MAX_MIN                         and it.get('requeue', 0) < QUEUED_TRIES:
                    out = sh(make_args(it))
                    mv = re.search(r'Kernel version (\d+) successfully pushed', out)
                    if mv:                        # the new version replaces (cancels) the stuck queued one
                        it['version'] = int(mv.group(1)); it['pushed_at'] = time.time()
                        it['requeue'] = it.get('requeue', 0) + 1; changed = True
                        save(q)
                        log(f"{it['name']}: stuck in QUEUED > {QUEUED_MAX_MIN} min -> pushed again as v{it['version']} (try {it['requeue']})")
                    else:
                        log(f"{it['name']}: stuck in QUEUED, re-push deferred: {out[-160:]}")
        running = sum(1 for it in q if it['state'] == 'pushed')
        for it in q:
            if it['state'] == 'new' and running < MAX_RUNNING:
                out = sh(make_args(it))
                ok = 'successfully pushed' in out
                if not ok and any(k in out.lower() for k in ('maximum', 'concurrent', 'session', 'timeout', '429',
                                                             'authentication')):   # expired key: retry, not fail
                    log(f"{it['name']}: push deferred (GPU sessions busy or network): {out[-160:]}")
                    break                         # keep state 'new'; retry next loop
                it['state'] = 'pushed' if ok else 'failed'; changed = True; running += int(ok)
                it['pushed_at'] = time.time()
                mv = re.search(r'Kernel version (\d+) successfully pushed', out)
                if mv:
                    it['version'] = int(mv.group(1))
                save(q)                           # at once: a later error in this pass must not cause a re-push
                log(f"{it['name']}: push {'ok' if ok else 'FAILED: ' + out[-300:]}")
        for it in q:
            if it['state'] == 'committed' and it.get('submit'):
                n_today = submissions_today()
                if n_today is None or n_today >= MAX_PER_DAY:
                    break                         # unknown count (network) or daily limit reached
                v = verify(it)
                if v is None:
                    continue                      # manifest not downloadable yet (rate limit): retry next loop
                if not v:
                    it['state'] = 'failed'; changed = True
                    log(f"{it['name']}: NOT submitted - commit used no GPU or had engine errors")
                    continue
                ver = ['-v', str(it['version'])] if it.get('version') else []     # no version known: the newest one
                before = list_submissions()
                if before is None:
                    continue
                refs0 = {ln.split()[0] for ln in before.splitlines() if ln[:1].strip() and ln.split()[0].isdigit()}
                out = sh(['kaggle', 'competitions', 'submit', COMP, '-k', f"ditygr/casmi26-{it['name']}",
                          *ver, '-f', 'submission.csv', '-m', it.get('msg', it['name'])])
                time.sleep(20)
                listed = list_submissions()
                new = [ln for ln in (listed or '').splitlines()            # a NEW ref with this message (messages of
                       if ln[:1].strip() and ln.split()[0].isdigit()       # sibling tests share long prefixes)
                       and ln.split()[0] not in refs0 and it.get('msg', it['name'])[:60] in ln]
                if not new:
                    log(f"{it['name']}: submit NOT confirmed, will retry ({out[-160:]})")
                    continue
                it['state'] = 'submitted'; it['submitted_at'] = dt.datetime.now(dt.timezone.utc).isoformat()
                changed = True
                log(f"{it['name']}: submitted and confirmed in the list")
        if changed:
            save(q)
        if all(it['state'] in ('submitted', 'failed') or (it['state'] == 'committed' and not it.get('submit')) for it in q):
            log('queue empty')
            return True
        return False


if __name__ == '__main__':
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 110)
