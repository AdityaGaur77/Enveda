"""Push a new version of each rebuilt variant (GPU), waiting out the concurrent-session limit."""
import json
import os
import subprocess
import sys
import time

sys.stdout = __import__('io').TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
BASE = r'C:\Users\adity\Downloads\Enveda\kaggle'
ENV = dict(os.environ, PYTHONUTF8='1')
NAMES = sys.argv[1:] or ['vcat', 'vcatp', 'vcatw', 'vcat1', 'vcat3', 'formula', 'e180lib']
LIMIT_WAIT_S, LIMIT_TRIES = 90, 30


def push(path):
    r = subprocess.run(['kaggle', 'kernels', 'push', '-p', '.'], cwd=path, capture_output=True, text=True, env=ENV)
    return r.returncode, ((r.stdout or '') + (r.stderr or '')).strip()


for name in NAMES:
    path = os.path.join(BASE, 'vt509-nist-' + name)
    meta = json.load(open(os.path.join(path, 'kernel-metadata.json'), encoding='utf8'))
    nb = [f for f in os.listdir(path) if f.endswith('.ipynb')][0]
    print('[%s] %s  nb=%d B  gpu=%s  ds=%d' % (name, meta['id'], os.path.getsize(os.path.join(path, nb)),
                                              meta.get('enable_gpu'), len(meta.get('dataset_sources', []))),
          flush=True)
    for attempt in range(LIMIT_TRIES):
        rc, out = push(path)
        if rc == 0 and ('successfully pushed' in out.lower() or 'Kernel version' in out):
            print('   pushed: %s' % out.replace('\n', ' | ')[-200:], flush=True)
            break
        if 'session count' in out or 'Maximum' in out or '429' in out:
            print('   session limit, wait %ds (try %d)' % (LIMIT_WAIT_S, attempt + 1), flush=True)
            time.sleep(LIMIT_WAIT_S)
            continue
        print('   FAILED rc=%d: %s' % (rc, out[-500:]), flush=True)
        break
    else:
        print('   gave up', flush=True)
