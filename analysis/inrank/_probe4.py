"""Scratch probe 4: what is inside each downloaded checkpoint. Not a deliverable."""
import os
import torch

BASE = os.path.join(os.environ['LOCALAPPDATA'], 'Temp', 'opencode')
paths = [
    ('ds_timstof/model.pt', 'ds_timstof'),
    ('ds_timstof/best_model.pt', 'ds_timstof'),
    ('ds_timstof/final_model.pt', 'ds_timstof'),
    ('ds_nas/fpnet_tf.pt', 'ds_nas'),
    ('ds_nas/fpnet_mlp.pt', 'ds_nas'),
    ('ds_nas/fpnet_cnn.pt', 'ds_nas'),
    ('ds_sota/spec2fp_model.pt', 'ds_sota'),
]
for rel, root in paths:
    p = os.path.join(BASE, root, rel.split('/', 1)[1])
    print('=' * 70)
    print(rel, os.path.getsize(p) / 1e6, 'MB')
    ck = torch.load(p, map_location='cpu', weights_only=False)
    if isinstance(ck, dict) and not any(hasattr(v, 'shape') for v in ck.values()):
        print('  top keys:', [k for k in list(ck.keys())[:20]])
    if isinstance(ck, dict):
        for k, v in ck.items():
            if hasattr(v, 'shape'):
                print('  ', k, tuple(v.shape), v.dtype)
            elif isinstance(v, dict):
                print('  ', k, '-> dict with', len(v), 'entries')
            elif isinstance(v, (int, float, str, bool, type(None))):
                print('  ', k, '=', v)
