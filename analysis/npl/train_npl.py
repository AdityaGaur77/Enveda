"""NPL: natural-product prior for the VT tier (VT_CFG 'NPL' + 'W_NPL', read by vt_core.npl_load / npl_logit).
MLP on the VT selected fingerprint bits (v2-pool fp_bits.npy): natural product (COCONUT / LOTUS rows of the v2 pool)
vs a PubChem compound of the same mass (pubchem tier, ik14 in no NP table).
The 250 enveda-np-examples answers are held out of training (gate: their median p_np).
py -3.14 -X utf8 analysis/npl/train_npl.py  -> analysis/npl/out/npl_v1.npz, report.json
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch

R = Path('C:/Users/adity/Downloads/Enveda'); OUT = R / 'analysis/npl/out'; OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(R / 'ext/ahmedberatozer__casmi26-v3-models/code'))
from casmi import chem
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
P = R / 'ext/ahmedberatozer__casmi26-v2-pool'; PC = R / 'ext/ahmedberatozer__casmi26-pubchem-tier'
N = 80000; H1, H2 = 256, 64; rng = np.random.default_rng(0); torch.manual_seed(0); t0 = time.time()
log = lambda *a: print(f'[{time.time() - t0:6.0f}s]', *a, flush=True)

bits = np.load(P / 'fp_bits.npy'); nb = len(bits)
meta = pd.read_parquet(P / 'pool_meta.parquet', columns=['key', 'smiles', 'mass', 'src'])
coco = set(pd.read_parquet(R / 'ext/yangkuangou__coconut-2026-10-casmi26-keys/coconut_casmi26_keys.parquet', columns=['official_key14']).official_key14)
NPK = coco | set(pd.read_parquet(R / 'ext/lotus/lotus_ik14_counts.parquet').index.astype(str)) | set(meta.key[meta.src > 1])
tr = pd.read_parquet(R / 'data/train.parquet', columns=['ingest_lib', 'inchikey14', 'normalized_smiles'])
ex = tr[tr.ingest_lib == 'enveda-np-examples'].drop_duplicates('inchikey14'); del tr
EXK = set(ex.inchikey14); log('np-examples', len(ex), 'NP keys', len(NPK))

# positives: NP rows of the pool (pool_fp = raw_fingerprint[bits], checked 1.0 match), gate molecules removed
pi = np.flatnonzero((meta.src.values > 1) & ~meta.key.isin(EXK).values & (meta.mass.values >= 150.5))   # pubchem tier starts at 150 Da
pi = np.sort(rng.choice(pi, N, replace=False))
pf = np.load(P / 'pool_fp.npy', mmap_mode='r')
Xp = np.unpackbits(pf[pi], axis=1)[:, :nb]; mp = meta.mass.values[pi]; log('positives', Xp.shape)

# negatives: one PubChem row near each positive's mass, not an NP
pm = np.load(PC / 'pc_mass.npy', mmap_mode='r'); po = np.load(PC / 'pc_off.npy', mmap_mode='r'); ps = np.load(PC / 'pc_smiles.npy', mmap_mode='r')
assert len(po) == len(pm) + 1 or len(po) == len(pm), (len(po), len(pm))
Xn = np.zeros((N, nb), np.uint8); mn = np.zeros(N); k = 0; tries = 0
for m in rng.permutation(mp):
    if k == N: break
    tries += 1
    j = int(np.clip(np.searchsorted(pm, m) + rng.integers(-300, 300), 0, len(pm) - 1))
    if len(po) == len(pm) + 1: smi = bytes(ps[po[j]:po[j + 1]]).decode('ascii', 'ignore')
    else: smi = bytes(ps[po[j]:po[j + 1] if j + 1 < len(po) else len(ps)]).decode('ascii', 'ignore')
    mol = Chem.MolFromSmiles(smi)
    if mol is None or Chem.MolToInchiKey(mol)[:14] in NPK: continue
    f = chem.raw_fingerprint(smi)
    if f is None: continue
    Xn[k] = f[bits]; mn[k] = pm[j]; k += 1
    if k % 10000 == 0: log('negatives', k, 'tries', tries)
Xn, mn = Xn[:k], mn[:k]; log('negatives done', k, 'mass gap median', float(np.median(np.abs(np.sort(mn) - np.sort(mp)[:k]))))

X = np.concatenate([Xp, Xn]); y = np.r_[np.ones(len(Xp)), np.zeros(len(Xn))].astype(np.float32); del Xp, Xn
perm = rng.permutation(len(y)); X, y = X[perm], y[perm]; hold = 10000
Xh, yh, X, y = X[:hold], y[:hold], X[hold:], y[hold:]

net = torch.nn.Sequential(torch.nn.Linear(nb, H1), torch.nn.ReLU(), torch.nn.Dropout(0.2),
                          torch.nn.Linear(H1, H2), torch.nn.ReLU(), torch.nn.Linear(H2, 1))   # indices 0 / 3 / 5 = npl_load keys
opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4); lossf = torch.nn.BCEWithLogitsLoss()


def logits(A):
    net.eval(); out = []
    with torch.no_grad():
        for a in range(0, len(A), 4096): out.append(net(torch.from_numpy(A[a:a + 4096].astype(np.float32))).squeeze(1).numpy())
    return np.concatenate(out)


def auc(s, t):
    r = pd.Series(s).rank().values; n1 = t.sum(); return float((r[t == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(t) - n1)))


for ep in range(4):
    net.train(); o = rng.permutation(len(y))
    for a in range(0, len(o), 512):
        b = o[a:a + 512]; opt.zero_grad()
        l = lossf(net(torch.from_numpy(X[b].astype(np.float32))).squeeze(1), torch.from_numpy(y[b])); l.backward(); opt.step()
    log('epoch', ep, 'holdout AUC', round(auc(logits(Xh), yh), 4))

# gate: the np-examples answers must look natural
F = [chem.raw_fingerprint(s) for s in ex.normalized_smiles]; F = np.stack([f[bits] for f in F if f is not None])
pex = 1 / (1 + np.exp(-logits(F)))
W = {k.replace('.', '_'): v.numpy() for k, v in net.state_dict().items()}
np.savez(OUT / 'npl_v1.npz', **W)

# self-check: the VT reader gives the same logits as torch
sys.path.insert(0, str(R / 'ref_notebooks')); import dec_vt_core as vc
Wv = vc.npl_load(OUT / 'npl_v1.npz'); rows = [np.flatnonzero(r) for r in Xh[:200]]
assert np.allclose(vc.npl_logit(Wv, rows), logits(Xh[:200]), atol=1e-3)
rep = dict(n_pos=int(y.sum() + yh.sum()), n_neg=int(len(y) + hold - y.sum() - yh.sum()), holdout_auc=round(auc(logits(Xh), yh), 4),
           np_examples=len(F), np_examples_median_p=round(float(np.median(pex)), 3), np_examples_frac_p_gt_05=round(float((pex > 0.5).mean()), 3),
           keys=sorted(W), shapes={k: list(v.shape) for k, v in W.items()}, nbits=nb)
json.dump(rep, open(OUT / 'report.json', 'w'), indent=1); log(json.dumps(rep))
