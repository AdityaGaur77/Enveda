import os, subprocess
env = dict(os.environ, PYTHONUTF8='1')
d = r'C:\Users\adity\AppData\Local\Temp\opencode\gpu_out_fi'
os.makedirs(d, exist_ok=True)
for args in (['--file-pattern', '^.*_audit\\.json$'],):
    r = subprocess.run(['kaggle', 'kernels', 'output', 'ditygr/casmi26-vt509-nist-fi', '-p', d, '-o'] + args,
                       capture_output=True, text=True, env=env)
    print('rc', r.returncode)
    print(((r.stdout or '') + (r.stderr or ''))[-1500:])
print(sorted(os.listdir(d)))
