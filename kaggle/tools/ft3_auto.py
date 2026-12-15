"""Unattended ft3 pipeline (2026-10-18): wait for ditygr/casmi26-glacier-ft3, check it on the panel, queue LB tests.

1. Poll the kernel every 10 min (max 16 h). ERROR / CANCEL -> download the log, write the report, stop.
2. COMPLETE -> download best.pt, last.pt, metrics.json, log to work/out_glacier_ft3_v2.
3. Panel (local CPU, analysis/fiora/panel_glacier.py): ft3 best / last, 'Unknown' token, [M+H]+, mean CE. Compare the
   config-R fusion z(FP) + 1.25 z(GL) with GL = raw mean of stock + ft2 (R) against stock + ft3 and stock + ft2 + ft3
   (stock and ft2 scores from work/fiora/panel_glacier.json).
4. Gate: if the best ft3 variant >= R - 0.005 on the panel (the panel is a weak proxy, so only a clear drop blocks),
   add 3 LB tests on base v60 to kaggle/queue.json (state new, submit true; best panel variant first) and start
   kaggle/tools/queue_runner.py detached (commits 2 at a time, max 5 submissions per UTC day incl. manual ones).
Report: work/ft3_auto_report.md; log: kaggle/ft3_auto.log.

python kaggle/tools/ft3_auto.py   (start detached; see HANDOFF.md)
"""
import datetime as dt
import json
import os
import subprocess
import sys
import time

import numpy as np

ROOT = r'C:/Users/adity/Downloads/Enveda'
KERNEL = 'ditygr/casmi26-glacier-ft3'
OUTDIR = f'{ROOT}/work/out_glacier_ft3_v2'
VENV_PY = f'{ROOT}/work/fiora_venv/Scripts/python.exe'
REPORT = f'{ROOT}/work/ft3_auto_report.md'
LOG = f'{ROOT}/kaggle/ft3_auto.log'
L_GL = 1.25
R_SET = {"ICE_GATE_TAU": -1.0, "ENG_PAIR_W": 0.15, "FINAL_CLEAN": 1, "PROMO_S_TAU": 6.0, "PROMO_POP_TAU": 5.0,
         "PROMO_REL_TAU": 250.0, "METRIC_FUSE": 1, "METRIC_TAIL": 1, "ICE_NOGL": 1, "FRAG_GAP_LAM": 1.0,
         "GL_CKPT": "casmi26-glacier-ft2/**/best.pt", "GL_INSTR": "Unknown", "GL_ENS": "raw",
         "GL_BLIND_CKPT": "casmi26-glacier-ft2/**/best.pt", "GL_LAM": 1.25}
FT3 = 'casmi26-glacier-ft3/**/best.pt'


def log(msg):
    line = f'{dt.datetime.now():%Y-%m-%d %H:%M:%S} {msg}'
    print(line, flush=True)
    open(LOG, 'a', encoding='utf-8').write(line + '\n')


def report(text):
    open(REPORT, 'a', encoding='utf-8').write(text + '\n')
    log('REPORT: ' + text.replace('\n', ' | ')[:400])


def sh(args, timeout=3600):
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        return (r.stdout + r.stderr).strip()
    except subprocess.TimeoutExpired:
        return 'TIMEOUT'


def wait_kernel():
    t_end = time.time() + 16 * 3600
    while time.time() < t_end:
        s = sh(['kaggle', 'kernels', 'status', KERNEL], 120)
        log(f'status: {s[-80:]}')
        if 'COMPLETE' in s:
            return 'complete'
        if 'ERROR' in s or 'CANCEL' in s:
            return 'error'
        time.sleep(600)
    return 'timeout'


def download():
    os.makedirs(OUTDIR, exist_ok=True)
    for _ in range(6):
        out = sh(['kaggle', 'kernels', 'output', KERNEL, '-p', OUTDIR, '--file-pattern',
                  r'(best\.pt|last\.pt|metrics\.json|\.log)$'], 1800)
        log(f'download: {out[-200:]}')
        if os.path.exists(f'{OUTDIR}/ft_out/best.pt'):
            return True
        time.sleep(900)                       # rate limit (429) or server error: wait and retry
    return False


def rr_of(s, ti):
    s = np.asarray(s, float); t = s[ti]
    return 1.0 / (1 + int((s > t).sum() + (s[np.arange(len(s)) != ti] == t).sum()))


def _z(v):
    v = np.asarray(v, float); ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.zeros_like(v)
    sd = v[ok].std(ddof=1)
    z = (v - v[ok].mean()) / sd if sd > 0 else np.zeros_like(v)
    z[~ok] = 0.0
    return z


def panel_compare():
    out = f'{ROOT}/work/fiora/panel_glacier_ft3.json'
    r = sh([VENV_PY, f'{ROOT}/analysis/fiora/panel_glacier.py', '--out', out,
            '--ckpt', f'ft3best={OUTDIR}/ft_out/best.pt|Unknown',
            '--ckpt', f'ft3last={OUTDIR}/ft_out/last.pt|Unknown'], 4 * 3600)
    log('panel_glacier: ' + r[-300:])
    base = json.load(open(f'{ROOT}/work/fiora/panel_glacier.json'))
    new = json.load(open(out))
    gl = {**base, **new}
    panel = json.load(open(f'{ROOT}/work/glacier_ft_data2/panel_eval.json'))
    combos = {'R (stock+ft2)': ('stock', 'ft2'), 'stock+ft3best': ('stock', 'ft3best'),
              'stock+ft2+ft3best': ('stock', 'ft2', 'ft3best'), 'stock+ft3last': ('stock', 'ft3last'),
              'ft3best alone (fused)': ('ft3best',), 'ft2 alone (fused)': ('ft2',)}
    res = {k: [] for k in combos}
    alone = {k: [] for k in ('stock', 'ft2', 'ft3best', 'ft3last')}
    for m in panel:
        cs = m['cands']
        if len(cs) < 2:
            continue
        ti = [i for i, c in enumerate(cs) if c['truth']][0]
        fp = np.array([c['fp'] for c in cs], float)
        sm = [c['smiles'] for c in cs]
        S = {t: np.array([gl[t].get(m['mid'], {}).get(s, np.nan) for s in sm]) for t in alone}
        if not np.isfinite(fp[ti]) or not np.isfinite(S['stock'][ti]):
            continue
        for t in alone:
            alone[t].append(rr_of(np.where(np.isfinite(S[t]), S[t], -1), ti))
        for k, mem in combos.items():
            g = np.nanmean(np.vstack([S[t] for t in mem]), 0)
            res[k].append(rr_of(_z(fp) + L_GL * _z(g), ti))
    lines = [f'| {k} | {len(v)} | {np.mean(v):.4f} |' for k, v in res.items()]
    lines += [f'| GLACIER {t} alone | {len(v)} | {np.mean(v):.4f} |' for t, v in alone.items()]
    report('\nPanel (molecules with [M+H]+), z(FP) + 1.25 z(GL mean):\n| variant | n | MRR |\n|---|---|---|\n' + '\n'.join(lines))
    return {k: float(np.mean(v)) for k, v in res.items()}


def queue_tests(order):
    q = json.load(open(f'{ROOT}/kaggle/queue.json', encoding='utf-8'))
    items = q if isinstance(q, list) else q['items']
    names = {it['name'] for it in items}
    tests = {
        'stock+ft3best': ('v60-r-ft3', dict(R_SET, GL_CKPT=FT3, GL_BLIND_CKPT=FT3),
                          'ft3 GLACIER (fragment-decoder fine-tune) replaces ft2 (ensemble partner + blind)'),
        'stock+ft2+ft3best': ('v60-r-ens3', dict(R_SET, GL_ENS_EXTRA=FT3 + '|Unknown'),
                              '+ ft3 GLACIER as 3rd ensemble member'),
        'ft3main': ('v60-r-ft3main', dict(R_SET, GL_CKPT=FT3),
                    'ft3 GLACIER replaces ft2 as ensemble partner; ft2 stays for molecules without [M+H]+'),
    }
    added = []
    for key in order + ['ft3main']:
        name, s, msg = tests[key]
        if name in names:
            continue
        items.append(dict(name=name, base='v60', set=s, submit=True, state='new',
                          msg=f'v60 (base 0.456 = R = Q + GL_LAM 1.25): {msg} [GPU]'))
        added.append(name)
    tmp = f'{ROOT}/kaggle/queue.json.tmp'
    json.dump(q, open(tmp, 'w', encoding='utf-8'), indent=1)
    os.replace(tmp, f'{ROOT}/kaggle/queue.json')
    report(f'Queued LB tests (submit true): {added}')
    flags = 0x00000008 | 0x00000200 if sys.platform == 'win32' else 0       # DETACHED_PROCESS | NEW_PROCESS_GROUP
    subprocess.Popen([sys.executable, f'{ROOT}/kaggle/tools/queue_runner.py', '1500'], cwd=ROOT,
                     creationflags=flags, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    report('queue_runner started (25 h); progress in kaggle/queue.log')


def main():
    report(f'\n## ft3 auto run started {dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M} UTC')
    st = wait_kernel()
    if st != 'complete':
        os.makedirs(OUTDIR, exist_ok=True)
        sh(['kaggle', 'kernels', 'output', KERNEL, '-p', OUTDIR, '--file-pattern', r'(metrics\.json|\.log)$'], 1800)
        report(f'ft3 kernel ended with status {st}; no tests queued. Log in {OUTDIR}.')
        return
    if not download():
        report('ft3 finished but best.pt could not be downloaded (rate limit?); no tests queued.')
        return
    try:
        m = json.load(open(f'{OUTDIR}/ft_out/metrics.json'))
        report(f"ft3 metrics: best {m.get('best')} | done {m.get('done')} | non-finite frag losses {m.get('n_bad_frag_loss')}")
    except Exception as e:
        report(f'metrics.json unreadable: {e!r}')
    res = panel_compare()
    r0 = res['R (stock+ft2)']
    cand = {k: res[k] for k in ('stock+ft3best', 'stock+ft2+ft3best')}
    best_k = max(cand, key=cand.get)
    if cand[best_k] >= r0 - 0.005:
        report(f'Gate PASSED: {best_k} {cand[best_k]:.4f} vs R {r0:.4f} (needs >= R - 0.005).')
        queue_tests(sorted(cand, key=cand.get, reverse=True))
    else:
        report(f'Gate FAILED: best ft3 variant {best_k} {cand[best_k]:.4f} < R {r0:.4f} - 0.005; no LB tests queued.')
    report('ft3 auto run finished.')


if __name__ == '__main__':
    try:
        main()
    except Exception as e:                       # leave a trace for the next session
        import traceback
        report('ft3 auto CRASHED: ' + repr(e) + '\n' + traceback.format_exc()[-1500:])
