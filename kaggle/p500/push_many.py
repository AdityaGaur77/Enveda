import os, subprocess, sys
env = dict(os.environ, PYTHONUTF8='1')
for d in sys.argv[1:]:
    p = r'C:\Users\adity\Downloads\Enveda\kaggle' + '\\' + d
    r = subprocess.run(['kaggle', 'kernels', 'push', '-p', '.'], cwd=p, capture_output=True, text=True, env=env)
    out = ((r.stdout or '') + (r.stderr or '')).strip().splitlines()
    keep = [l for l in out if 'version' in l.lower() or 'error' in l.lower() or 'fail' in l.lower() or 'bad' in l.lower()]
    print('==', d, '| rc', r.returncode)
    for l in (keep or out[-3:]):
        print('   ', l.strip()[:300])
