import os
hits = []
for r, d, fs in os.walk('.'):
    for f in fs:
        if f in ('gl_fuse.py', 'ice_fuse.py', 'fuse.py'):
            hits.append(os.path.join(r, f))
print('\n'.join(hits[:60]))
print('total', len(hits))
# checkpoints
ck = []
for r, d, fs in os.walk('.'):
    for f in fs:
        if f.endswith(('.ckpt', '.pt', '.pth', '.safetensors')) and ('ice' in r.lower() or 'glacier' in r.lower() or 'iceberg' in r.lower()):
            ck.append(os.path.join(r, f))
print('ckpts', len(ck))
print('\n'.join(ck[:20]))
