"""Bounded auto-submitter for 2026-11-28, v2 (audit-gated).

v1 burned a slot: it submitted `formula` whose commit run is a *dry run* (audit status
"commit dry run: submission.csv untouched"), uploading the untouched base lists. v2 refuses to submit
any kernel whose audit does not report that the cell actually applied.

Queue entry = (token, kernel, message, audit_filename, required_status_prefix[, required_positive_field]).
  - audit_filename None  -> no gate (kernel has no audit)
  - status must start with required_status_prefix, and the named field must be > 0

Every submission carries a unique token that is later found in the competition submission list, so the
watcher can be restarted at any time without double-submitting.

Usage:  python kaggle/tools/watch_submit_1128.py [--once] [--cap 5] [--minutes 360]
Kill:   create kaggle/tools/WATCH_STOP, or kill the PID
"""
import argparse, datetime, json, os, subprocess, tempfile, time

C = 'enveda-CASMI26-molecule-id-mass-spectra'
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
STOP = os.path.join(HERE, 'WATCH_STOP')
LOG = os.path.join(HERE, 'watch_submit_1128.log')
AUDIT_CACHE = os.path.join(tempfile.gettempdir(), 'opencode', 'w_audit')

QUEUE = [
    # lookup: rank1 = the duplicate row's annotation. Decides whether the train label is the compound.
    ('p28lookup',  'casmi26-vt509-nist-lookup',  'applied', 'changed',
     'p28lookup rank1 = duplicate-row annotation: is the train label the compound or a relabelled decoy PROBE',
     'lookup_audit.json'),
    # formula hybrid: only after its commit run is flipped to apply (see _FT_COMMIT_DRY).
    ('p28formula', 'casmi26-vt509-nist-formula', 'applied', 'changed',
     'p28formula hybrid exact-formula slot hygiene + same-formula enveda-180 backfill',
     'formula_audit.json'),
    ('p28negmode', 'casmi26-vt509-nist-negmode', 'applied', 'changed',
     'p28negmode negative-mode MetFrag-lite rerank on the negative-only molecules',
     'negmode_audit.json'),
]


def log(msg):
    line = f'{datetime.datetime.now(datetime.timezone.utc):%Y-%m-%d %H:%M:%S}Z {msg}'
    print(line, flush=True)
    with open(LOG, 'a', encoding='utf-8') as h:
        h.write(line + '\n')


def kaggle(*args, timeout=900):
    try:
        p = subprocess.run(['kaggle', *args], capture_output=True, text=True,
                           encoding='utf-8', errors='replace', cwd=ROOT, timeout=timeout)
        return p.stdout + p.stderr
    except Exception as e:
        return 'ERROR ' + repr(e)


def today_submissions():
    out = kaggle('competitions', 'submissions', C)
    day = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d')
    return [l for l in out.splitlines() if day in l]


def already(token):
    return any(token in row for row in today_submissions())


def kernel_status(kernel):
    out = kaggle('kernels', 'status', f'ditygr/{kernel}')
    if 'has status' not in out:
        return 'MISSING'
    if 'COMPLETE' in out:
        return 'COMPLETE'
    if 'RUNNING' in out:
        return 'RUNNING'
    return out.strip()[-40:]


def audit_gate(kernel, audit_name, status_prefix, field):
    """True only when the kernel's own audit says the cell applied and changed something."""
    if audit_name is None:
        return True, 'no audit gate'
    d = os.path.join(AUDIT_CACHE, kernel)
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, audit_name)
    if os.path.exists(p):
        os.remove(p)
    pattern = '^' + audit_name.replace('.', r'\.') + '$'
    out = kaggle('kernels', 'output', f'ditygr/{kernel}', '-p', d, '--file-pattern', pattern, '-o')
    if not os.path.exists(p):
        return False, f'audit {audit_name} not downloadable ({out.strip().splitlines()[-1][:120] if out.strip() else ""})'
    try:
        a = json.load(open(p, encoding='utf-8'))
    except Exception as e:
        return False, f'audit unreadable: {e!r}'
    st = str(a.get('status', ''))
    if not st.startswith(status_prefix):
        return False, f'audit status {st!r} != {status_prefix!r} -> would be a no-op'
    if field and int(a.get(field, 0)) <= 0:
        return False, f'audit {field}={a.get(field)!r} -> nothing changed'
    return True, f'audit ok ({st}, {field}={a.get(field)})'


def submit(kernel, message):
    out = kaggle('competitions', 'submit', C, '-k', f'ditygr/{kernel}', '-v', '1',
                 '-f', 'submission.csv', '-m', message)
    ok = 'Successfully submitted' in out or 'submitted to' in out.lower()
    tail = out.strip().splitlines()[-1][:160] if out.strip() else ''
    log(f'  submit {kernel}: {"OK" if ok else "no confirmation"} | {tail}')
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--once', action='store_true')
    ap.add_argument('--cap', type=int, default=5)
    ap.add_argument('--minutes', type=float, default=360.0)
    ap.add_argument('--poll', type=float, default=240.0)
    a = ap.parse_args()
    deadline = time.time() + a.minutes * 60
    log(f'watcher v2 start | cap {a.cap}/day | queue {[q[0] for q in QUEUE]}')
    while True:
        if os.path.exists(STOP):
            log('WATCH_STOP present -> exit')
            return
        n = len(today_submissions())
        if n >= a.cap:
            log(f'daily cap reached ({n}/{a.cap}) -> exit')
            return
        for token, kernel, prefix, field, msg, audit in QUEUE:
            if len(today_submissions()) >= a.cap:
                break
            if already(token):
                continue
            st = kernel_status(kernel)
            if st != 'COMPLETE':
                log(f'{token}: kernel {st} -> wait')
                continue
            ok, why = audit_gate(kernel, audit, prefix, field)
            if not ok:
                log(f'{token}: AUDIT GATE -> skip ({why})')
                continue
            log(f'{token}: COMPLETE + {why}, submitting (slot {len(today_submissions()) + 1}/{a.cap})')
            if submit(kernel, msg):
                time.sleep(60)
        leftover = [q[0] for q in QUEUE if not already(q[0])]
        log(f'pass done | today={len(today_submissions())}/{a.cap} | not yet submitted={leftover}')
        if a.once:
            return
        if not leftover:
            log('queue exhausted -> exit')
            return
        if time.time() > deadline:
            log('time budget exhausted -> exit')
            return
        time.sleep(a.poll)


if __name__ == '__main__':
    main()
