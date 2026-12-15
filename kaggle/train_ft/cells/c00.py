# FPNet timsTOF fine-tune pilot: does instrument-matched fine-tuning help on unseen enveda-np-examples molecules?
# Holds out all enveda-np-examples structures, measures FPNet A on them (pool-window MRR@25 by f.z), fine-tunes A with the
# same window-contrastive objective (correct structure vs +-10 ppm pool look-alikes), mostly on timsTOF spectra, re-measures.
import os, sys, glob, time, json
import numpy as np, pandas as pd, torch, torch.nn.functional as Fn
T0 = time.time()
STEPS, EVAL_EVERY, BATCH, LR, P_TIMS = 4000, 1000, 64, 2e-5, 0.7


def find(pattern):
    hits = sorted(glob.glob(f'/kaggle/input/**/{pattern}', recursive=True), key=len)
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


CODE = os.path.dirname(os.path.dirname(find('casmi26-v4b-models/**/casmi/engine.py')))
MOD_A = find('casmi26-v4b-models/**/fpnet_0.pt')
POOL_DIR = os.path.dirname(find('pool_meta.parquet'))
COMP = os.path.dirname(find('test.parquet'))
sys.path.insert(0, CODE)
os.makedirs('work', exist_ok=True)
for f in ['pool_meta.parquet', 'pool_fp.npy', 'fp_bits.npy', 'train_structs.parquet']:
    if not os.path.exists(f'work/{f}'):
        os.symlink(os.path.join(POOL_DIR, f), f'work/{f}')
from casmi.build import build_spec_cache
from casmi import fpnet
from casmi.traindata import Data, window_mrr
build_spec_cache(os.path.join(COMP, 'train.parquet'), 'work')
meta = pd.read_parquet('work/spec_meta.parquet', columns=['sid', 'lib'])
np_sids = np.unique(meta.sid.values[meta.lib.values == 9])
pd.DataFrame({'sid': np_sids, 'fold': 'np'}).to_parquet('work/split.parquet', index=False)
dev = 'cuda'
D = Data(dev, K=63, ppm=10.0, seed=0, holdout_folds=('np',))
np_ids = np.where(meta.lib.values == 9)[0]
tims_tr = D.tr[meta.lib.values[D.tr] == 0]
print('cache + data ready', f'{time.time()-T0:.0f}s', '| train spectra', len(D.tr), '| timsTOF train', len(tims_tr),
      '| panel spectra', len(np_ids), torch.cuda.get_device_name(0), flush=True)

model = fpnet.load_model(MOD_A, dev)
log = {'base_panel_mrr': window_mrr(model, D, np_ids, dev, merged=True)[0]}
print('FPNet A panel MRR (merged per structure+polarity):', round(log['base_panel_mrr'], 4), flush=True)

model.train()
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
scaler = torch.amp.GradScaler('cuda')
rng = np.random.default_rng(1)
best, hist = log['base_panel_mrr'], []
for step in range(1, STEPS + 1):
    n_t = int(rng.binomial(BATCH, P_TIMS))
    ids = np.concatenate([rng.choice(tims_tr, n_t), rng.choice(D.tr, BATCH - n_t)])
    inp, pos, cand = D.batch(ids, merge_p=0.3, aug=True)
    with torch.autocast('cuda', dtype=torch.float16):
        z, _ = model(*inp)
    Fb = fpnet.unpack_gpu(D.PFP[cand], D.nbits)                       # (B, K+1, nbits)
    s = torch.einsum('bkn,bn->bk', Fb, z.float())
    loss = Fn.cross_entropy(s, torch.zeros(len(ids), dtype=torch.long, device=dev))
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt); scaler.update()
    if step % 200 == 0:
        print(f'step {step} loss {loss.item():.4f} {time.time()-T0:.0f}s', flush=True)
    if step % EVAL_EVERY == 0:
        mrr = window_mrr(model, D, np_ids, dev, merged=True)[0]
        model.train()
        hist.append((step, mrr))
        print(f'== step {step}: panel MRR {mrr:.4f} (base {log["base_panel_mrr"]:.4f})', flush=True)
        if mrr > best:
            best = mrr
            fpnet.save_ckpt('/kaggle/working/fpnet_ft.pt', model, step, extra=dict(base='fpnet_0 (A)', panel_mrr=mrr))
log['history'] = hist; log['best'] = best
json.dump(log, open('/kaggle/working/ft_log.json', 'w'), indent=1)
import shutil; shutil.rmtree('work', ignore_errors=True)
print('done', log, f'{time.time()-T0:.0f}s')
