import os, subprocess
env = dict(os.environ, PYTHONUTF8='1')
ks = ['vcat', 'vcatp', 'vcat-cpu', 'vcat3-cpu', 'formula-cpu']
for k in ks:
    r = subprocess.run(['kaggle', 'kernels', 'status', 'ditygr/casmi26-vt509-nist-' + k], capture_output=True, text=True, env=env)
    line = [l for l in ((r.stdout or '') + (r.stderr or '')).splitlines() if 'status' in l.lower()]
    print(k, '->', (line[0] if line else '?').strip().split('has status ')[-1])
