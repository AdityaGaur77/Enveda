# Natural-product fine-tune of FPNet full1 (the engine-1 model) with the recipe validated on FPNet A in casmi26-ft-np:
# window-contrastive objective, batches drawn mostly from train structures that are also COCONUT natural products
# (pool src == 3), part of the negatives replaced by same-formula pool look-alikes. full1 saw every training fold, so
# nothing is held out and there is no clean score here; the output checkpoint is judged on the leaderboard.
# Output: /kaggle/working/fpnet_full1np.pt (same format as fpnet_full1.pt).
import os, sys, glob, time, json
import numpy as np, pandas as pd, torch, torch.nn.functional as Fn
T0 = time.time()
STEPS, BATCH, LR, P_NP, HARD = 2000, 64, 2e-5, 0.7, 0.5     # set from the casmi26-ft-np result


def find(pattern):
    hits = sorted(glob.glob(f'/kaggle/input/**/{pattern}', recursive=True), key=len)
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


CODE = os.path.dirname(os.path.dirname(find('casmi26-v4b-models/**/casmi/engine.py')))
MOD_FULL1 = find('casmi26-fpnet-full1/**/fpnet_full1.pt')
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
pd.DataFrame({'sid': np.zeros(0, np.int64), 'fold': np.zeros(0, object)}).to_parquet('work/split.parquet', index=False)
dev = 'cuda'
D = Data(dev, K=63, ppm=10.0, seed=0, holdout_folds=())
np_ids = np.where(meta.lib.values == 9)[0]
pm = pd.read_parquet('work/pool_meta.parquet', columns=['src', 'formula'])
SRC = pm.src.values.astype(np.int64)
FID = pd.factorize(pm.formula.values)[0].astype(np.int64)
np_tr = D.tr[SRC[D.sid2pid[D.sid[D.tr]]] == 3]
print('cache + data ready', f'{time.time()-T0:.0f}s', '| train spectra', len(D.tr), '| NP train spectra', len(np_tr),
      torch.cuda.get_device_name(0), flush=True)
rng = np.random.default_rng(2)


def hard_negatives(pos, frac):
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


model = fpnet.load_model(MOD_FULL1, dev)
log = {'panel_mrr_before (memorized)': window_mrr(model, D, np_ids, dev, merged=True)[0]}
model.train()
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
scaler = torch.amp.GradScaler('cuda')
for step in range(1, STEPS + 1):
    n_np = int(rng.binomial(BATCH, P_NP))
    ids = np.concatenate([rng.choice(np_tr, n_np), rng.choice(D.tr, BATCH - n_np)])
    items = [D.item(int(i), 0.3, True) for i in ids]
    inp = fpnet.collate(items, dev)
    pos = D.sid2pid[D.sid[ids]]
    cand = torch.as_tensor(np.concatenate([pos[:, None], hard_negatives(pos, HARD)], 1), device=dev)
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
        print(f'step {step} loss {loss.item():.4f} {time.time()-T0:.0f}s', flush=True)
model.eval()
log['panel_mrr_after (memorized)'] = window_mrr(model, D, np_ids, dev, merged=True)[0]
fpnet.save_ckpt('/kaggle/working/fpnet_full1np.pt', model, 40000 + STEPS,
                extra=dict(base='fpnet_full1', recipe=dict(steps=STEPS, lr=LR, p_np=P_NP, hard=HARD)))
json.dump(log, open('/kaggle/working/ft_log.json', 'w'), indent=1)
import shutil; shutil.rmtree('work', ignore_errors=True)
print('done', log, f'{time.time()-T0:.0f}s')
