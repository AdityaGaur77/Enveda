"""Wait for the four vcat CPU twins, then download audit + the two submission snapshots for the rank-movement check."""
import os, subprocess, time

ENV = dict(os.environ, PYTHONUTF8='1')
NAMES = ['vcatp', 'vcatw', 'vcat1', 'vcat3']
OUT = r'C:\Users\adity\AppData\Local\Temp\opencode\vcat_cpu_out'
DONE = ('COMPLETE', 'ERROR', 'CANCEL_ACKNOWLEDGED', 'CANCELED')


def status(kid):
    r = subprocess.run(['kaggle', 'kernels', 'status', kid], capture_output=True, text=True, env=ENV)
    txt = (r.stdout or '') + (r.stderr or '')
    return txt.split('has status')[1].strip().strip('"') if 'has status' in txt else 'NOT_PUSHED'


deadline = time.time() + 3000
while time.time() < deadline:
    st = {n: status('ditygr/casmi26-vt509-nist-%s-cpu' % n) for n in NAMES}
    print(time.strftime('%H:%M:%S'), {n: s.replace('KernelWorkerStatus.', '') for n, s in st.items()}, flush=True)
    if all(s.split('.')[-1] in DONE for s in st.values()):
        break
    time.sleep(60)

for n in NAMES:
    d = os.path.join(OUT, n)
    os.makedirs(d, exist_ok=True)
    for pattern in ('vcat_audit\\.json$', 'submission_pre_vcat\\.csv$', '^submission\\.csv$'):
        r = subprocess.run(['kaggle', 'kernels', 'output', 'ditygr/casmi26-vt509-nist-%s-cpu' % n, '-p', d, '-o',
                            '--file-pattern', pattern], capture_output=True, text=True, env=ENV)
        if r.returncode:
            print(n, pattern, 'download rc', r.returncode, flush=True)
    print(n, sorted(os.listdir(d)), flush=True)
