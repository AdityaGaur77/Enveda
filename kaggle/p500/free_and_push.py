"""Delete the two stale queued GPU kernels that hold both batch GPU slots, then push rr8full."""
import io, os, subprocess, sys, time
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
ENV = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
DOOM = ['ditygr/casmi26-vt509-nist-vcatp', 'ditygr/casmi26-vt509-nist-e180lib']

for kid in DOOM:
    r = subprocess.run(['kaggle', 'kernels', 'delete', '-y', kid], capture_output=True, text=True, env=ENV)
    out = ((r.stdout or '') + (r.stderr or '')).strip().replace('\n', ' | ')
    print('delete %-45s rc=%d %s' % (kid, r.returncode, out[-160:]), flush=True)

time.sleep(20)
path = r'C:\Users\adity\Downloads\Enveda\kaggle\vt509-nist-rr8full'
for attempt in range(1, 41):
    r = subprocess.run(['kaggle', 'kernels', 'push', '-p', '.'], cwd=path, capture_output=True, text=True, env=ENV)
    out = ((r.stdout or '') + (r.stderr or '')).strip()
    if 'Maximum batch GPU session count' in out:
        print('try %d: still 2 GPUs busy, wait 60s' % attempt, flush=True)
        time.sleep(60)
        continue
    print('push rc=%d: %s' % (r.returncode, out.replace('\n', ' | ')[-300:]), flush=True)
    break
else:
    print('gave up: GPU slots never freed', flush=True)
