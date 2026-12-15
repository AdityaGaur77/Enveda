import os, subprocess, time
env = dict(os.environ, PYTHONUTF8='1')
for k in ['vcatp']:
    for attempt in range(3):
        d = r'C:\Users\adity\AppData\Local\Temp\opencode\vcat_out\%s' % k
        os.makedirs(d, exist_ok=True)
        r = subprocess.run(['kaggle', 'kernels', 'output', 'ditygr/casmi26-vt509-nist-' + k, '-p', d, '-o',
                            '--file-pattern', 'vcat_audit\\.json$'], capture_output=True, text=True, env=env)
        p = os.path.join(d, 'vcat_audit.json')
        print('attempt', attempt, 'rc', r.returncode, 'exists', os.path.exists(p))
        if os.path.exists(p):
            print(open(p, encoding='utf8').read()[:1600])
            break
        time.sleep(20)
