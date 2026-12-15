"""Build CPU twins for the vcat family and push them, waiting for freed sessions when the limit is hit."""
import json, os, shutil, subprocess, sys, time

BASE = r'C:\Users\adity\Downloads\Enveda\kaggle'
ENV = dict(os.environ, PYTHONUTF8='1')
VARIANTS = ['vcat', 'vcatp', 'vcatw', 'vcat1', 'vcat3']
LIMIT_WAIT_S = 60
LIMIT_TRIES = 40


def build(name):
    src = os.path.join(BASE, 'vt509-nist-' + name)
    dst = os.path.join(BASE, 'vt509-nist-%s-cpu' % name)
    os.makedirs(dst, exist_ok=True)
    meta = json.load(open(os.path.join(src, 'kernel-metadata.json'), encoding='utf8'))
    nb = [f for f in os.listdir(src) if f.endswith('.ipynb')][0]
    shutil.copyfile(os.path.join(src, nb), os.path.join(dst, nb))
    meta['id'] += '-cpu'
    meta['title'] += ' cpu'
    meta['enable_gpu'] = False
    meta.pop('machine_shape', None)
    meta['is_private'] = True
    json.dump(meta, open(os.path.join(dst, 'kernel-metadata.json'), 'w', encoding='utf8'), indent=2, ensure_ascii=False)
    return dst, meta['id']


def status(kid):
    r = subprocess.run(['kaggle', 'kernels', 'status', kid], capture_output=True, text=True, env=ENV)
    txt = (r.stdout or '') + (r.stderr or '')
    if 'has status' in txt:
        return txt.split('has status')[1].strip().strip('"')
    return 'NOT_PUSHED' if r.returncode else txt.strip()[:80]


def push(path):
    r = subprocess.run(['kaggle', 'kernels', 'push', '-p', '.'], cwd=path, capture_output=True, text=True, env=ENV)
    return r.returncode, ((r.stdout or '') + (r.stderr or '')).strip()


for name in VARIANTS:
    path, kid = build(name)
    st = status(kid)
    print('[%s] %s -> %s' % (name, kid, st), flush=True)
    if st != 'NOT_PUSHED':
        continue
    for attempt in range(LIMIT_TRIES):
        rc, out = push(path)
        if rc == 0 and 'successfully pushed' in out:
            print('[%s] pushed %s' % (name, kid), flush=True)
            break
        if 'session count' in out or 'Maximum' in out:
            print('[%s] session limit, waiting %ds (try %d)' % (name, LIMIT_WAIT_S, attempt + 1), flush=True)
            time.sleep(LIMIT_WAIT_S)
            continue
        print('[%s] push failed rc=%d: %s' % (name, rc, out[-300:]), flush=True)
        break
    else:
        print('[%s] gave up after %d tries' % (name, LIMIT_TRIES), flush=True)

print('final statuses:', flush=True)
for name in VARIANTS:
    print(' ', name, status('ditygr/casmi26-vt509-nist-%s-cpu' % name), flush=True)
