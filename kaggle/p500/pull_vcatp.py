import os, subprocess
env = dict(os.environ, PYTHONUTF8='1')
d = r'C:\Users\adity\AppData\Local\Temp\opencode\vcat_out'
for k in ['vcatp']:
    dd = os.path.join(d, k)
    os.makedirs(dd, exist_ok=True)
    r = subprocess.run(['kaggle', 'kernels', 'output', 'ditygr/casmi26-vt509-nist-' + k, '-p', dd, '-o',
                        '--file-pattern', '^.*_audit\\.json$'], capture_output=True, text=True, env=env)
    print(k, 'rc', r.returncode)
    print(((r.stdout or '') + (r.stderr or ''))[-600:])
    print(sorted(os.listdir(dd)))
    p = os.path.join(dd, 'vcat_audit.json')
    if os.path.exists(p):
        print(open(p, encoding='utf8').read()[:1500])
r = subprocess.run(['kaggle', 'kernels', 'push', '-p', '.'], cwd=r'C:\Users\adity\Downloads\Enveda\kaggle\vt509-nist-vcat3',
                   capture_output=True, text=True, env=env)
print('push vcat3 rc', r.returncode, ((r.stdout or '') + (r.stderr or '')).strip()[-400:])
