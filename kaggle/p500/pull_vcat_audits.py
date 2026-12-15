import os, subprocess
ENV = dict(os.environ, PYTHONUTF8='1')
for n in ['vcat3', 'vcat1', 'vcatw', 'vcatp']:
    d = r'C:\Users\adity\AppData\Local\Temp\opencode\vcat_cpu_out\%s' % n
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, 'vcat_audit.json')
    if not os.path.exists(p):
        r = subprocess.run(['kaggle', 'kernels', 'output', 'ditygr/casmi26-vt509-nist-%s-cpu' % n, '-p', d, '-o',
                            '--file-pattern', 'vcat_audit\\.json$'], capture_output=True, text=True, env=ENV)
        print(n, 'pull rc', r.returncode)
    if os.path.exists(p):
        print('==', n)
        print(open(p, encoding='utf8').read()[:900])
