import os, subprocess
env = dict(os.environ, PYTHONUTF8='1')
out = r'C:\Users\adity\AppData\Local\Temp\opencode\cpu_out'
for k in ['e180lib-cpu', 'fi-cpu', 'formula-cpu']:
    d = os.path.join(out, k)
    os.makedirs(d, exist_ok=True)
    r = subprocess.run(['kaggle', 'kernels', 'output', 'ditygr/casmi26-vt509-nist-' + k, '-p', d, '-o'],
                       capture_output=True, text=True, env=env)
    print('==', k, 'rc', r.returncode)
    tail = ((r.stdout or '') + (r.stderr or '')).strip().splitlines()[-6:]
    for l in tail:
        print('   ', l.strip()[:200])
    for f in sorted(os.listdir(d))[:20]:
        print('    file', f, os.path.getsize(os.path.join(d, f)))
