# CL1: contrastive spectrum -> molecule retrieval (Kaggle script kernel)
import os, sys, glob, json, math, time, random, subprocess, functools

CFG = dict(TRAIN_MIN=420, BATCH=256, K=7, K_HARD=5, LR=3e-4, WD=0.01, WARMUP=1000, EVAL_EVERY=2000,
           SEED=0, SMOKE=False, WORKERS=4, VAL_N=2000, PANEL_N=None, CACHE=40000, VERSION="cl1-v1")
INPUT = os.environ.get("CL1_INPUT", "/kaggle/input")
WORK = os.environ.get("CL1_WORK", "/kaggle/working")
if os.environ.get("CL1_SMOKE") == "1":
    CFG.update(SMOKE=True, TRAIN_MIN=2, BATCH=16, WORKERS=0, VAL_N=300, PANEL_N=12, EVAL_EVERY=100, WARMUP=20, CACHE=5000)

try:
    import rdkit  # noqa
except Exception:
    _tag = f"cp{sys.version_info.major}{sys.version_info.minor}"     # wheel must match the running Python
    w = sorted(glob.glob(os.path.join(INPUT, "**", f"rdkit-*{_tag}*.whl"), recursive=True))
    if not w:
        raise RuntimeError(f"no rdkit wheel for {_tag} under {INPUT} (attach ditygr/rdkit-cp313-wheel or metric/rdkit-2026-3-3-wheel)")
    print("installing rdkit from", w, flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", w[0]])

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*")

# ----------------------------------------------------------------------------------------------
# VOCABULARIES / FEATURISERS  (reusable verbatim at inference time)
# ----------------------------------------------------------------------------------------------
ADDUCTS = ['[M+H]+', '[M-H]-', '[M+Na]+', '[M+CHO2]-', '[M+NH4]+', '[M+K]+', '[M+Cl]-',
           '[M-H2O+H]+', '[M+H-2H2O]+', '[M-H2O-H]-']
ADDUCT_ALIAS = {'[M+CH2O2-H]-': '[M+CHO2]-', '[M-2H2O+H]+': '[M+H-2H2O]+'}   # panel spellings
INSTRS = ['TIMS', 'Orbitrap', 'QTOF']
INSTR_ALIAS = {'timsTOF': 'TIMS'}
ADDUCT2ID = {a: i for i, a in enumerate(ADDUCTS)}   # unknown -> len(ADDUCTS)
INSTR2ID = {a: i for i, a in enumerate(INSTRS)}     # unknown -> len(INSTRS)
MAX_PEAKS = 64
MOL_DIM = 2048 + 167

def adduct_id(a):
    a = ADDUCT_ALIAS.get(a, a)
    return ADDUCT2ID.get(a, len(ADDUCTS))

def instr_id(s):
    s = INSTR_ALIAS.get(s, s)
    return INSTR2ID.get(s, len(INSTRS))

def ce_value(ce):
    """float / list of floats / None -> float (nan if unknown)"""
    if ce is None:
        return float('nan')
    if isinstance(ce, (list, tuple, np.ndarray)):
        ce = [c for c in ce if c is not None]
        return float(np.mean(ce)) if len(ce) else float('nan')
    return float(ce)

_MORGAN = None
def mol_feat(smiles):
    """SMILES -> uint8[2215] (Morgan r2 2048 count clipped to 255 | MACCS 167) or None if invalid.
    The model applies log1p to the first 2048 entries."""
    global _MORGAN
    if _MORGAN is None:
        _MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    try:
        m = Chem.MolFromSmiles(smiles)
        if m is None:
            return None
        c = np.minimum(_MORGAN.GetCountFingerprintAsNumPy(m), 255).astype(np.uint8)
        mk = MACCSkeys.GenMACCSKeys(m)
        a = np.zeros((167,), dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(mk, a)
        return np.concatenate([c, a])
    except Exception:
        return None

def spec_tokens(mz, it, prec):
    """-> (pmz float32[64], pit float32[64], n). top-64 by intensity with mz < prec+0.5,
    intensity sqrt'd and normalised to max 1; zero padded."""
    mz = np.asarray(mz, dtype=np.float32); it = np.asarray(it, dtype=np.float32)
    k = (mz < prec + 0.5) & np.isfinite(mz) & np.isfinite(it)
    mz, it = mz[k], np.maximum(it[k], 0)
    if len(mz) > MAX_PEAKS:
        top = np.argpartition(-it, MAX_PEAKS - 1)[:MAX_PEAKS]
        mz, it = mz[top], it[top]
    it = np.sqrt(it)
    if len(it) and it.max() > 0:
        it = it / it.max()
    pmz = np.zeros(MAX_PEAKS, np.float32); pit = np.zeros(MAX_PEAKS, np.float32)
    pmz[:len(mz)] = mz; pit[:len(it)] = it
    return pmz, pit, len(mz)

def spec_batch(items):
    """items: list of (mz, it, prec, adduct_str, instr_str, ce) -> dict of tensors for CL1.encode_spec"""
    toks = [spec_tokens(m, i, p) for m, i, p, _, _, _ in items]
    n = np.array([t[2] for t in toks])
    return dict(pmz=torch.from_numpy(np.stack([t[0] for t in toks])),
                pit=torch.from_numpy(np.stack([t[1] for t in toks])),
                pad=torch.from_numpy(np.arange(MAX_PEAKS)[None] >= n[:, None]),
                prec=torch.tensor([float(x[2]) for x in items], dtype=torch.float32),
                adduct=torch.tensor([adduct_id(x[3]) for x in items]),
                instr=torch.tensor([instr_id(x[4]) for x in items]),
                ce=torch.tensor([ce_value(x[5]) for x in items], dtype=torch.float32))

SPEC_KEYS = ['pmz', 'pit', 'pad', 'prec', 'adduct', 'instr', 'ce']

# ----------------------------------------------------------------------------------------------
# MODEL  (reusable verbatim)
# ----------------------------------------------------------------------------------------------
def sinus(x, nfreq=64, wmin=0.01, wmax=1000.0):
    """x [...] -> [..., 2*nfreq] sinusoidal encoding, wavelengths log-spaced wmin..wmax."""
    x = x.float()
    lam = torch.logspace(math.log10(wmin), math.log10(wmax), nfreq, device=x.device)
    ang = x[..., None] * (2 * math.pi / lam)
    return torch.cat([ang.sin(), ang.cos()], -1)

class MolEncoder(nn.Module):
    def __init__(self, dim_out=512, hid=1024, drop=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(MOL_DIM, hid), nn.GELU(), nn.LayerNorm(hid), nn.Dropout(drop),
                                 nn.Linear(hid, dim_out))
    def forward(self, x):  # x uint8/float [N, 2215]
        x = x.float()
        x = torch.cat([torch.log1p(x[:, :2048]), x[:, 2048:]], 1)
        return F.normalize(self.net(x).float(), dim=-1)

class SpecEncoder(nn.Module):
    def __init__(self, d=256, layers=4, heads=8, ff=1024, drop=0.1, dim_out=512):
        super().__init__()
        self.tok = nn.Linear(128 + 128 + 1, d)
        self.cls = nn.Parameter(torch.zeros(d))
        self.adduct = nn.Embedding(len(ADDUCTS) + 1, d)
        self.instr = nn.Embedding(len(INSTRS) + 1, d)
        self.prec = nn.Linear(128, d)
        self.ce = nn.Linear(128, d)
        self.ce_unk = nn.Parameter(torch.zeros(d))
        layer = nn.TransformerEncoderLayer(d, heads, ff, drop, activation='gelu', batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, dim_out)
    def forward(self, pmz, pit, pad, prec, adduct, instr, ce):
        feats = torch.cat([sinus(pmz), sinus(prec[:, None] - pmz), torch.log(pit.float() + 1e-3)[..., None]], -1)
        tok = self.tok(feats)
        ce_nan = torch.isnan(ce)
        cev = self.ce(sinus(torch.nan_to_num(ce, nan=0.0), wmin=0.1, wmax=1000.0))
        cev = torch.where(ce_nan[:, None], self.ce_unk[None].expand_as(cev).to(cev.dtype), cev)
        cls = self.cls[None] + self.adduct(adduct) + self.instr(instr) + self.prec(sinus(prec, wmin=0.1, wmax=10000.0)) + cev
        x = torch.cat([cls[:, None].to(tok.dtype), tok], 1)
        mask = torch.cat([torch.zeros_like(pad[:, :1]), pad], 1)
        h = self.enc(x, src_key_padding_mask=mask)
        return F.normalize(self.out(self.norm(h[:, 0])).float(), dim=-1)

class CL1(nn.Module):
    def __init__(self):
        super().__init__()
        self.mol = MolEncoder()
        self.spec = SpecEncoder()
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))  # temperature 0.07
    def forward(self, pmz, pit, pad, prec, adduct, instr, ce, mol_x):  # DataParallel-friendly
        return self.spec(pmz, pit, pad, prec, adduct, instr, ce), self.mol(mol_x)
    def encode_spec(self, b):
        return self.spec(*[b[k] for k in SPEC_KEYS])
    def encode_mol(self, x):
        return self.mol(x)

# ----------------------------------------------------------------------------------------------
# DATA
# ----------------------------------------------------------------------------------------------
def find(name):
    r = sorted(glob.glob(os.path.join(INPUT, "**", name), recursive=True))
    if not r:
        raise FileNotFoundError(f"{name} not found under {INPUT}")
    return r[0]

@functools.lru_cache(maxsize=CFG["CACHE"])
def cached_feat(smiles):
    return mol_feat(smiles)

class TrainDS(torch.utils.data.Dataset):
    def __init__(self, df, decoys, K, K_HARD):
        self.mz, self.it = df.mz.values, df.it.values
        self.prec = df.prec.values.astype(np.float32)
        self.adduct, self.instr = df.adduct.values, df.instr.values
        self.ce = df.ce.values.astype(np.float32)
        self.smiles, self.sid = df.smiles.values, df.sid.values.astype(np.int64)
        self.decoys, self.K, self.K_HARD = decoys, K, K_HARD
    def __len__(self):
        return len(self.sid)
    def __getitem__(self, i):
        pos = cached_feat(self.smiles[i])
        if pos is None:
            return self[random.randrange(len(self))]
        dec = []
        d = self.decoys.get(int(self.sid[i]))
        if d is not None:
            hard, rnd = list(d[0]), list(d[1])
            random.shuffle(hard); random.shuffle(rnd)
            nh = min(len(hard), self.K_HARD)
            pick = hard[:nh] + rnd[:self.K - nh]
            if len(pick) < self.K:
                pick += hard[nh:nh + self.K - len(pick)]
            for s in pick:
                f = cached_feat(s)
                if f is not None:
                    dec.append(f)
        sp = spec_batch([(self.mz[i], self.it[i], float(self.prec[i]), self.adduct[i], self.instr[i], float(self.ce[i]))])
        return sp, pos, dec, int(self.sid[i])

def collate(items):
    sp = {k: torch.cat([it[0][k] for it in items]) for k in SPEC_KEYS}
    pos = torch.from_numpy(np.stack([it[1] for it in items]))
    dec = [f for it in items for f in it[2]]
    owner = torch.tensor([j for j, it in enumerate(items) for _ in it[2]], dtype=torch.long)
    dec = torch.from_numpy(np.stack(dec)) if dec else torch.zeros((0, MOL_DIM), dtype=torch.uint8)
    return sp, pos, dec, owner, torch.tensor([it[3] for it in items])

def load_decoys(path):
    d = pd.read_parquet(path)
    return {int(s): (list(h) if h is not None else [], list(r) if r is not None else [])
            for s, h, r in zip(d.sid.values, d.hard.values, d.rand.values)}

# ----------------------------------------------------------------------------------------------
# EVAL
# ----------------------------------------------------------------------------------------------
_FEAT_EVAL = {}
def feats_for(smiles_list):
    out = []
    for s in smiles_list:
        if s not in _FEAT_EVAL:
            _FEAT_EVAL[s] = mol_feat(s)
        out.append(_FEAT_EVAL[s])
    return out

@torch.no_grad()
def embed_mols(model, smiles_list, dev, bs=1024):
    fs = feats_for(smiles_list)
    ok = [i for i, f in enumerate(fs) if f is not None]
    E = torch.zeros(len(smiles_list), 512)
    for a in range(0, len(ok), bs):
        idx = ok[a:a + bs]
        x = torch.from_numpy(np.stack([fs[i] for i in idx])).to(dev)
        E[idx] = model.encode_mol(x).float().cpu()
    return E, np.array([f is not None for f in fs])

@torch.no_grad()
def embed_specs(model, items, dev, bs=256):
    out = []
    for a in range(0, len(items), bs):
        b = {k: v.to(dev) for k, v in spec_batch(items[a:a + bs]).items()}
        out.append(model.encode_spec(b).float().cpu())
    return torch.cat(out) if out else torch.zeros(0, 512)

def mrr_pess(scores, truth_idx):
    s = np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=-np.inf)   # missing scores rank last
    if not np.isfinite(s[truth_idx]):
        return 0.0
    return 1.0 / float(max(1, (s >= s[truth_idx]).sum()))   # pessimistic ties (includes the truth itself)

def zs(x):
    x = np.asarray(x, dtype=np.float64)
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return np.zeros_like(x)
    z = (x - x[ok].mean()) / (x[ok].std() + 1e-9)
    z[~ok] = 0.0                                     # missing scores count as average
    return z

def eval_val(model, val_df, decoys, dev):
    items, cands = [], []
    for r in val_df.itertuples():
        d = decoys.get(int(r.sid))
        if d is None or len(d[0]) + len(d[1]) == 0:
            continue
        items.append((r.mz, r.it, float(r.prec), r.adduct, r.instr, float(r.ce)))
        cands.append([r.smiles] + list(d[0]) + list(d[1]))
    if not items:
        return dict(val_mrr=float('nan'), val_n=0)
    S = embed_specs(model, items, dev)
    allsm = sorted({s for c in cands for s in c})
    E, ok = embed_mols(model, allsm, dev)
    pos = {s: i for i, s in enumerate(allsm)}
    rr = []
    for j, c in enumerate(cands):
        idx = [pos[s] for s in c if ok[pos[s]]]
        if not ok[pos[c[0]]]:
            continue
        sc = (E[idx] @ S[j]).numpy()
        rr.append(mrr_pess(sc, 0))
    return dict(val_mrr=float(np.mean(rr)), val_n=len(rr))

def eval_panel(model, panel, dev):
    allsm = sorted({c['smiles'] for m in panel for c in m['cands']})
    E, ok = embed_mols(model, allsm, dev)
    pos = {s: i for i, s in enumerate(allsm)}
    res = {k: [] for k in ['m', 'f0.5', 'f1', 'f2', 'fp']}
    for m in panel:
        sp = [(s['mz'], s['it'], s['prec'], s['adduct'], s['instrument'], s.get('ce_ev')) for s in m['spectra']
              if ADDUCT_ALIAS.get(s['adduct'], s['adduct']) in ADDUCT2ID]
        cs = [c for c in m['cands'] if ok[pos[c['smiles']]]]
        ti = [i for i, c in enumerate(cs) if c['truth']]
        if not ti:
            continue
        if not sp:
            for k in res:
                res[k].append(1.0 / len(cs))
            continue
        S = F.normalize(embed_specs(model, sp, dev).mean(0), dim=-1)
        sc = (E[[pos[c['smiles']] for c in cs]] @ S).numpy()
        fp = np.array([c['fp'] for c in cs], dtype=np.float64)
        res['m'].append(mrr_pess(sc, ti[0])); res['fp'].append(mrr_pess(fp, ti[0]))
        for w in (0.5, 1, 2):
            res[f'f{w}'].append(mrr_pess(zs(fp) + w * zs(sc), ti[0]))
    return dict(panel_mrr=float(np.mean(res['m'])), panel_fp_mrr=float(np.mean(res['fp'])),
                panel_fuse={w: float(np.mean(res[f'f{w}'])) for w in ('0.5', '1', '2')}, panel_n=len(res['m']))

def evaluate(model, val_df, decoys, panel, dev, step, elapsed):
    model.eval()
    out = dict(step=step, min=round(elapsed / 60, 2))
    out.update(eval_val(model, val_df, decoys, dev))
    out.update(eval_panel(model, panel, dev))
    model.train()
    print(json.dumps(out), flush=True)
    return out

# ----------------------------------------------------------------------------------------------
# TRAIN
# ----------------------------------------------------------------------------------------------
def save_ckpt(model, path, metrics):
    torch.save(dict(model=model.state_dict(), config=CFG, version=CFG["VERSION"], adducts=ADDUCTS,
                    adduct_alias=ADDUCT_ALIAS, instrs=INSTRS, instr_alias=INSTR_ALIAS,
                    max_peaks=MAX_PEAKS, mol_dim=MOL_DIM, metrics=metrics), path)

def main():
    random.seed(CFG["SEED"]); np.random.seed(CFG["SEED"]); torch.manual_seed(CFG["SEED"])
    smoke = CFG["SMOKE"]
    dev = torch.device("cuda" if torch.cuda.is_available() and not smoke else "cpu")
    ngpu = torch.cuda.device_count() if dev.type == "cuda" else 0
    print("device", dev, "gpus", ngpu, "cfg", CFG, flush=True)
    out_dir = os.path.join(WORK, "cl1_out"); os.makedirs(out_dir, exist_ok=True)

    cols = ['sid', 'smiles', 'adduct', 'ce', 'prec', 'split', 'mz', 'it', 'instr']
    df = pd.read_parquet(find("train_items.parquet"), columns=cols)
    decoys = load_decoys(find("decoys.parquet"))
    panel = json.load(open(find("panel_eval.json")))
    if CFG["PANEL_N"]:
        panel = panel[:CFG["PANEL_N"]]
    val_df = df[df.split == 'val']
    val_df = val_df.sample(n=min(CFG["VAL_N"], len(val_df)), random_state=0)
    tr = df[df.split == 'train']
    if smoke:
        tr = tr.iloc[:2000]
    tr = tr.reset_index(drop=True)
    del df
    print(f"train {len(tr)} val {len(val_df)} panel {len(panel)} decoy sids {len(decoys)}", flush=True)

    ds = TrainDS(tr, decoys, CFG["K"], CFG["K_HARD"])
    nw = CFG["WORKERS"]
    dl_kw = dict(num_workers=nw, persistent_workers=True, prefetch_factor=4) if nw > 0 else {}
    dl = torch.utils.data.DataLoader(ds, batch_size=CFG["BATCH"], shuffle=True, drop_last=True,
                                     collate_fn=collate, pin_memory=dev.type == "cuda", **dl_kw)
    model = CL1().to(dev)
    net = torch.nn.DataParallel(model) if ngpu > 1 else model
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
    nodecay = [p for n, p in model.named_parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=CFG["WD"]), dict(params=nodecay, weight_decay=0.0)], lr=CFG["LR"])
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    budget = CFG["TRAIN_MIN"] * 60.0
    t0 = time.time(); step = 0; best = (-1, -1); metrics_log = []; done = False
    model.train()
    while not done:
        for sp, pos, dec, owner, sid in dl:
            el = time.time() - t0
            if el >= budget:
                done = True; break
            warm = min(1.0, (step + 1) / CFG["WARMUP"])
            cosf = 0.5 * (1 + math.cos(math.pi * min(1.0, el / budget)))   # cosine over the time budget
            lr = CFG["LR"] * warm * cosf
            for g in opt.param_groups:
                g["lr"] = lr
            B = pos.shape[0]
            sp = {k: v.to(dev, non_blocking=True) for k, v in sp.items()}
            mol_x = torch.cat([pos, dec]).to(dev, non_blocking=True)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                s_emb, m_emb = net(*[sp[k] for k in SPEC_KEYS], mol_x)
            scale = model.logit_scale.exp().clamp(max=100.0)
            logits = (s_emb.float() @ m_emb.float().T) * scale
            ar = torch.arange(B, device=dev)
            owner_d, sid_d = owner.to(dev), sid.to(dev)
            mask = torch.zeros_like(logits, dtype=torch.bool)
            mask[:, :B] = (sid_d[:, None] == sid_d[None]) & ~torch.eye(B, dtype=torch.bool, device=dev)  # same molecule
            if dec.shape[0]:
                mask[:, B:] = owner_d[None] != ar[:, None]       # decoys only for their own spectrum
            logits = logits.masked_fill(mask, -1e4)
            loss = F.cross_entropy(logits, ar)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            step += 1
            if step % 50 == 0 or (smoke and step % 10 == 0):
                print(f"step {step} loss {loss.item():.4f} lr {lr:.2e} T {1/scale.item():.4f} "
                      f"{(time.time()-t0)/step:.3f}s/step", flush=True)
            if step % CFG["EVAL_EVERY"] == 0:
                m = evaluate(model, val_df, decoys, panel, dev, step, time.time() - t0)
                metrics_log.append(m)
                key = (m['panel_mrr'], m['val_mrr'])
                if key > best:
                    best = key; save_ckpt(model, os.path.join(out_dir, "best.pt"), m)
                save_ckpt(model, os.path.join(out_dir, "last.pt"), m)
        if step == 0 and not done:
            raise RuntimeError("no batches produced")
    m = evaluate(model, val_df, decoys, panel, dev, step, time.time() - t0)
    metrics_log.append(m)
    if (m['panel_mrr'], m['val_mrr']) > best or not os.path.exists(os.path.join(out_dir, "best.pt")):
        best = (m['panel_mrr'], m['val_mrr']); save_ckpt(model, os.path.join(out_dir, "best.pt"), m)
    save_ckpt(model, os.path.join(out_dir, "last.pt"), m)
    json.dump(dict(version=CFG["VERSION"], steps=step, best=dict(panel_mrr=best[0], val_mrr=best[1]),
                   final=m, history=metrics_log, config=CFG), open(os.path.join(out_dir, "metrics.json"), "w"), indent=1)
    print("done", step, "steps; best", best, flush=True)

if __name__ == "__main__":
    main()
