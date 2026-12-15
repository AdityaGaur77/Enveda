# FPNet natural-product fine-tune pilot: does NP-weighted fine-tuning (optionally with same-formula hard negatives)
# help on unseen enveda-np-examples molecules? Holds out every enveda-np-examples structure, measures FPNet A on them
# (pool-window MRR@25 by f.z, spectra merged per structure+polarity), fine-tunes A with the window-contrastive objective
# (correct structure vs +-10 ppm pool look-alikes) on batches drawn mostly from train structures that are also COCONUT
# natural products (pool src == 3), and re-measures. Variants run one after another from the same start checkpoint.
import os, sys, glob, time, json
import numpy as np, pandas as pd, torch, torch.nn.functional as Fn
T0 = time.time()
STEPS, EVAL_EVERY, BATCH, LR, P_NP = 4000, 1000, 64, 2e-5, 0.7
VARIANTS = [dict(name='np70', hard=0.0), dict(name='np70_hard50', hard=0.5)]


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
pm = pd.read_parquet('work/pool_meta.parquet', columns=['src', 'formula'])
SRC = pm.src.values.astype(np.int64)
FID = pd.factorize(pm.formula.values)[0].astype(np.int64)
tr_pid = D.sid2pid[D.sid[D.tr]]
np_tr = D.tr[SRC[tr_pid] == 3]                       # train spectra of COCONUT natural products (panel held out)
print('cache + data ready', f'{time.time()-T0:.0f}s', '| train spectra', len(D.tr), '| NP train spectra', len(np_tr),
      '| panel spectra', len(np_ids), torch.cuda.get_device_name(0), flush=True)
rng = np.random.default_rng(1)


def hard_negatives(pos, frac):
    """D.negatives (random +-10 ppm window members) with up to frac*K replaced by same-formula window members."""
    negs = D.negatives(pos)
    k_hard = int(D.K * frac)
    if k_hard <= 0:
        return negs
    for r, p in enumerate(pos):
        m = D.pmass[p]; tol = m * 10e-6
        lo = np.searchsorted(D.pmass, m - tol, 'left'); hi = np.searchsorted(D.pmass, m + tol, 'right')
        cand = np.arange(lo, hi)
        same = cand[(FID[cand] == FID[p]) & (cand != p)]
        n = min(len(same), k_hard)
        if n:
            negs[r, :n] = rng.choice(same, n, replace=False)
    return negs


def batch(ids, frac):
    items = [D.item(int(i), 0.3, True) for i in ids]
    inp = fpnet.collate(items, dev)
    pos = D.sid2pid[D.sid[ids]]
    cand = torch.as_tensor(np.concatenate([pos[:, None], hard_negatives(pos, frac)], 1), device=dev)
    return inp, cand


base = window_mrr(fpnet.load_model(MOD_A, dev), D, np_ids, dev, merged=True)[0]
log = {'base_panel_mrr': base, 'variants': {}}
print('FPNet A panel MRR (merged per structure+polarity):', round(base, 4), flush=True)
for V in VARIANTS:
    model = fpnet.load_model(MOD_A, dev)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    scaler = torch.amp.GradScaler('cuda')
    hist = []
    for step in range(1, STEPS + 1):
        n_np = int(rng.binomial(BATCH, P_NP))
        ids = np.concatenate([rng.choice(np_tr, n_np), rng.choice(D.tr, BATCH - n_np)])
        inp, cand = batch(ids, V['hard'])
        with torch.autocast('cuda', dtype=torch.float16):
            z, _ = model(*inp)
        Fb = fpnet.unpack_gpu(D.PFP[cand], D.nbits)
        s = torch.einsum('bkn,bn->bk', Fb, z.float())
        loss = Fn.cross_entropy(s, torch.zeros(len(ids), dtype=torch.long, device=dev))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update()
        if step % 500 == 0:
            print(f"{V['name']} step {step} loss {loss.item():.4f} {time.time()-T0:.0f}s", flush=True)
        if step % EVAL_EVERY == 0:
            mrr = window_mrr(model, D, np_ids, dev, merged=True)[0]
            model.train()
            hist.append((step, mrr))
            print(f"== {V['name']} step {step}: panel MRR {mrr:.4f} (base {base:.4f})", flush=True)
    log['variants'][V['name']] = dict(V, history=hist, best=max(m for _, m in hist))
    del model, opt; torch.cuda.empty_cache()
json.dump(log, open('/kaggle/working/ft_log.json', 'w'), indent=1)
import shutil; shutil.rmtree('work', ignore_errors=True)
print('done', json.dumps(log), f'{time.time()-T0:.0f}s')
