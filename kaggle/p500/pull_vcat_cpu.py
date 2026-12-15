import os, subprocess
ENV = dict(os.environ, PYTHONUTF8='1')
d = r'C:\Users\adity\AppData\Local\Temp\opencode\vcat_cpu_out\vcat'
os.makedirs(d, exist_ok=True)
for pattern in ('vcat_audit\\.json$', 'submission_pre_vcat\\.csv$', '^submission\\.csv$'):
    r = subprocess.run(['kaggle', 'kernels', 'output', 'ditygr/casmi26-vt509-nist-vcat-cpu', '-p', d, '-o',
                        '--file-pattern', pattern], capture_output=True, text=True, env=ENV)
    print(pattern, 'rc', r.returncode)
print(sorted(os.listdir(d)))
p = os.path.join(d, 'vcat_audit.json')
if os.path.exists(p):
    print(open(p, encoding='utf8').read()[:1200])
