# MIST fine-tune: spectrum -> Morgan r2 4096-bit fingerprint (what FRIGID conditions on), starting from mist_msg_aug (MIT).
# Inputs (private dataset ditygr/casmi26-mist-ft-assets, built by analysis/mist_ft/prep.py from data/train.parquet):
#   mist_init.pt, mist_scaled/ (model code + feat.py), excluded_ik14.txt (clean holdout), mist_ft_data.npz.
# Outputs (/kaggle/working): mist_ft_last.pt (hourly), mist_ft_best.pt (best val timsTOF Tanimoto), log.jsonl.
# Checkpoints hold {state_dict, config, step, hours, val} only (torch.load weights_only=True safe).
# Local smoke test: MIST_FT_DS=<dir> OUT=<dir> MAX_STEPS=3 BATCH=8 EPOCH_SAMPLES=24 WORKERS=0 VAL_MAX=64 python train_mist_ft.py
import glob, json, math, os, sys, time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as Fn

T0 = time.time()
E = os.environ.get
CFG = dict(train_hours=float(E('TRAIN_HOURS', 7.5)), lr=float(E('LR', 5e-5)), wd=0.01, warmup=int(E('WARMUP', 1000)),
           batch=int(E('BATCH', 256)), epoch_samples=int(E('EPOCH_SAMPLES', 1_000_000)), ckpt_every_s=3600,
           aug_drop=0.2, int_w=float(E('INT_W', 0.25)), w_tims=3.0, w_np=2.0, workers=int(E('WORKERS', 4)),
           max_steps=int(E('MAX_STEPS', 0)), val_max=int(E('VAL_MAX', 0)), seed=0)
OUT = E('OUT', '/kaggle/working'); os.makedirs(OUT, exist_ok=True)


def find(name):
    root = E('MIST_FT_DS')
    hits = [os.path.join(root, name)] if root else glob.glob(f'/kaggle/input/**/{name}', recursive=True)
    assert hits and os.path.exists(hits[0]), f'missing {name}'
    return hits[0]


DS = os.path.dirname(find('mist_init.pt'))
sys.path.insert(0, DS)
from mist_scaled.scaled_mist import ScaledMIST  # noqa: E402
from mist_scaled.feat import collate  # noqa: E402

LOG = open(f'{OUT}/log.jsonl', 'a')


def log(**k):
    k['t_h'] = round((time.time() - T0) / 3600, 3)
    print(json.dumps(k), flush=True); LOG.write(json.dumps(k) + '\n'); LOG.flush()


# ---------------------------------------------------------------- data
Z = np.load(find('mist_ft_data.npz'))
FORM, INTEN, OFF, ION, MOL, SPLIT, TIMS = (Z[k] for k in ('form', 'inten', 'off', 'ion', 'mol', 'split', 'tims'))
FP, NPS, IK14, NSPEC, LIB = Z['fp'], Z['np_score'].astype(np.float32), Z['ik14'], Z['nspec'], Z['lib']
EXCL = set(open(find('excluded_ik14.txt')).read().split())
TR = np.nonzero(SPLIT == 0)[0]
leak = [IK14[m] for m in np.unique(MOL[TR]) if IK14[m] in EXCL]
assert not leak, f'{len(leak)} training molecules are in the holdout, e.g. {leak[:5]}'
W = (1 / np.sqrt(NSPEC[MOL[TR]])) * np.where(TIMS[TR], CFG['w_tims'], 1.0) * np.where(NPS[MOL[TR]] > 0, CFG['w_np'], 1.0)
W = W / W.sum()
log(event='data', spectra=len(SPLIT), train=len(TR), train_mols=int(len(np.unique(MOL[TR]))), excluded=len(EXCL),
    val_tims=int((SPLIT == 1).sum()), val_panel=int((SPLIT == 2).sum()), libs=list(Z['lib_names']),
    share_tims=float(W[TIMS[TR]].sum()), share_np=float(W[NPS[MOL[TR]] > 0].sum()), cfg=CFG)


def fpbits(mols):
    return torch.from_numpy(np.unpackbits(FP[mols], axis=1, bitorder='little').astype(np.float32))


def target(ids):
    return fpbits(MOL[ids])


def feats(ids):
    return [(FORM[OFF[j]:OFF[j + 1]], INTEN[OFF[j]:OFF[j + 1]].astype(np.float32), int(ION[j])) for j in ids]


class Batches(torch.utils.data.Dataset):
    def __init__(self, batches, aug):
        self.b, self.aug = batches, aug

    def __len__(self):
        return len(self.b)

    def __getitem__(self, i):
        ids = self.b[i]
        rng = np.random.default_rng(int(ids[0]) * 7919 + i)
        return collate(feats(ids), self.aug, rng), target(ids)


# ---------------------------------------------------------------- model
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ck = torch.load(find('mist_init.pt'), map_location='cpu', weights_only=True)
MODEL = ScaledMIST(**ck['config']); MODEL.load_state_dict(ck['state_dict'], strict=True)


class Wrap(nn.Module):  # DataParallel cannot gather the aux dict (it holds ints): return tensors only
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, batch):
        p, aux = self.m(batch)
        return (p, *aux['int_preds'])


NET = Wrap(MODEL).to(dev)
if torch.cuda.device_count() > 1:
    NET = nn.DataParallel(NET)
OPT = torch.optim.AdamW(MODEL.parameters(), lr=CFG['lr'], weight_decay=CFG['wd'])
use_amp = dev.type == 'cuda'
SCALER = torch.amp.GradScaler('cuda', enabled=use_amp)


def to_dev(b):
    return {k: v.to(dev, non_blocking=True) for k, v in b.items()}


def bce(p, y):
    return Fn.binary_cross_entropy(p.float().clamp(1e-6, 1 - 1e-6), y)


def loss_fn(outs, y):
    loss = bce(outs[0], y)
    if CFG['int_w'] > 0:  # coarse heads vs OR-folded targets (bit j of d bits = OR of bits j mod d)
        loss = loss + CFG['int_w'] * sum(bce(p, y.view(len(y), -1, p.shape[1]).amax(1)) for p in outs[1:]) / (len(outs) - 1)
    return loss


@torch.no_grad()
def evaluate(s):
    ids = np.nonzero(SPLIT == s)[0]
    if s == 2:  # panel: only the enveda-np-examples spectra (the other libraries' spectra of those molecules are held out too)
        ids = ids[LIB[ids] == list(Z['lib_names']).index('enveda-np-examples')]
    if CFG['val_max']:
        ids = ids[:CFG['val_max']]
    NET.eval()
    P = []
    for i in range(0, len(ids), 512):
        with torch.autocast('cuda', dtype=torch.float16, enabled=use_amp):
            P.append(NET(to_dev(collate(feats(ids[i:i + 512]))))[0].float().cpu())
    NET.train()
    P = torch.cat(P)
    m = torch.from_numpy(MOL[ids]).long()
    um, inv = torch.unique(m, return_inverse=True)
    Pm = torch.zeros(len(um), 4096).index_add_(0, inv, P) / torch.bincount(inv)[:, None]  # mean over a molecule's spectra
    Y = fpbits(um.numpy()).bool()
    r = Pm.argsort(1).argsort(1).float() + 1
    npos = Y.sum(1).float(); nneg = 4096 - npos
    ok = (npos > 0) & (nneg > 0)
    auc = ((r * Y).sum(1) - npos * (npos + 1) / 2) / (npos * nneg)
    tani = {}
    for t in np.round(np.arange(0.10, 0.61, 0.05), 2):
        b = Pm >= t
        tani[float(t)] = float(((b & Y).sum(1) / (b | Y).sum(1).clamp(min=1)).mean())
    bt = max(tani, key=tani.get)
    return dict(n_mols=len(um), auc=round(float(auc[ok].mean()), 4), tani=round(tani[bt], 4), thr=bt,
                tani_0187=round(float((((Pm >= 0.187) & Y).sum(1) / ((Pm >= 0.187) | Y).sum(1).clamp(min=1)).mean()), 4))


def save(name, step, val):
    sd = {k: v.detach().float().cpu() for k, v in MODEL.state_dict().items()}
    torch.save(dict(state_dict=sd, config=ck['config'], step=step, hours=round((time.time() - T0) / 3600, 3), val=val),
               f'{OUT}/{name}.tmp')
    os.replace(f'{OUT}/{name}.tmp', f'{OUT}/{name}')


# ---------------------------------------------------------------- train
def main():
    global use_amp
    budget = CFG['train_hours'] * 3600
    v = dict(tims=evaluate(1), panel=evaluate(2)); log(event='val', epoch=0, step=0, **v)
    best, step, last_ck, t_train, rng, ep, bad = v['tims']['tani'], 0, time.time(), time.time(), np.random.default_rng(CFG['seed']), 0, 0
    done = False
    while not done:
        ep += 1
        ids = rng.choice(TR, size=CFG['epoch_samples'], p=W)
        nb = len(ids) // CFG['batch']
        dl = torch.utils.data.DataLoader(Batches(ids[:nb * CFG['batch']].reshape(nb, -1), CFG['aug_drop']), batch_size=None,
                                         shuffle=False, num_workers=CFG['workers'], pin_memory=dev.type == 'cuda',
                                         prefetch_factor=4 if CFG['workers'] else None)
        tl, tn, te = 0.0, 0, time.time()
        for batch, y in dl:
            frac = (time.time() - t_train) / budget
            lr = CFG['lr'] * min(1.0, (step + 1) / CFG['warmup']) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
            for g in OPT.param_groups:
                g['lr'] = lr
            with torch.autocast('cuda', dtype=torch.float16, enabled=use_amp):
                outs = NET(to_dev(batch))
            loss = loss_fn(outs, y.to(dev, non_blocking=True))
            if not torch.isfinite(loss):
                bad += 1
                if bad > 50 and use_amp:
                    use_amp = False; log(event='amp_off', step=step)
                OPT.zero_grad(set_to_none=True); continue
            bad = 0
            OPT.zero_grad(set_to_none=True)
            SCALER.scale(loss).backward()
            SCALER.unscale_(OPT); nn.utils.clip_grad_norm_(MODEL.parameters(), 1.0)
            SCALER.step(OPT); SCALER.update()
            step += 1; tl += float(loss); tn += 1
            if step % 200 == 0:
                log(event='train', epoch=ep, step=step, loss=round(tl / tn, 5), lr=lr, sps=round(tn * CFG['batch'] / (time.time() - te), 1))
            if time.time() - last_ck > CFG['ckpt_every_s']:
                save('mist_ft_last.pt', step, v); last_ck = time.time(); log(event='ckpt', step=step)
            if frac >= 1.0 or (CFG['max_steps'] and step >= CFG['max_steps']):
                done = True; break
        v = dict(tims=evaluate(1), panel=evaluate(2))
        log(event='val', epoch=ep, step=step, loss=round(tl / max(tn, 1), 5), **v)
        if v['tims']['tani'] > best:
            best = v['tims']['tani']; save('mist_ft_best.pt', step, v); log(event='best', step=step, tani=best)
    save('mist_ft_last.pt', step, v)
    log(event='done', step=step, best_val_tims_tani=best)


if __name__ == '__main__':
    main()
