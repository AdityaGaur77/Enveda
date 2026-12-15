# casmi26 GLACIER fine-tune v3 = v2 + the fragment (breakpoint) decoder trained with MAGMa-style fragment labels
# (analysis/glacier_ft/magma_labels.py: depth-2 FragmentEngine, each top peak -> its lowest-score fragment).
# Starts from the v2 checkpoint; all parameters train; loss += FRAG_W * GLACIER frag_loss (aux over decoder layers).
# casmi26 GLACIER fine-tune v2: Enveda timsTOF (own instrument token) + NP-like public library spectra.
# Changes vs v1 (glacier_ft.py): per-item instrument token (TIMS rows -> TIMS_TOKEN, an untrained slot of the
# checkpoint), library rows keep Orbitrap / QTOF; items of one structure share a batch and a feature cache;
# separate val for timsTOF and library structures; best checkpoint by the all-adduct panel score.
#
# 1. Panel eval of the base checkpoint (250 enveda-np-examples molecules, timsTOF; candidates = top same-formula
#    PubChem structures by the honest FPNet A+B score). Variants: instrument token, multi-CE handling, adducts.
# 2. Contrastive fine-tune: each Enveda-180 spectrum vs its structure and N_DEC same-formula decoys (pool + PubChem).
#    Loss = SPEC_W * cosine(spec) + CONTR_W * InfoNCE over entropy distances (no MAGMa fragment loss; the breakpoint
#    decoder is frozen, the encoder and the intensity decoder learn). All 10 test adducts that Enveda-180 has.
# 3. Val (held-out Enveda-180 structures) and panel eval of the fine-tuned model; checkpoints in the gl_runner format.
import os, sys, json, time, math, random, glob, types, traceback
import numpy as np, pandas as pd

T0 = time.time()
CFG = dict(MODE='train',          # 'train' | 'eval' (base checkpoint eval only)
           BASE_EVAL='min',           # 'min' (pipeline setting + val) | 'all' (also Orbitrap token, CE each, all adducts)
           LR=2e-5, WARMUP=300, TRAIN_MIN=300.0, FRAG_W=0.1, START='casmi26-glacier-ft2/ft_out/best.pt', BUDGET=80000, N_DEC=7, N_HARD=4, TAU=0.05, SPEC_W=1.0, CONTR_W=1.0,
           EVAL_EVERY_MIN=75.0, VAL_N=700, SEED=0, INSTR='QTOF', TIMS_TOKEN='Unknown', WORKERS=4, CLIP=1.0,
           MAX_MOL_STEP=128, FEAT_CACHE=500, LIB_REPEAT=3)
KIN = os.environ.get('GLFT_INPUT', '/kaggle/input')            # local smoke test: GLFT_INPUT, GLFT_WORK, GLFT_SMOKE=1
KWORK = os.environ.get('GLFT_WORK', '/kaggle/working')
SMOKE = os.environ.get('GLFT_SMOKE') == '1'
if SMOKE:
    CFG.update(TRAIN_MIN=1.5, EVAL_EVERY_MIN=0.75, VAL_N=12, WORKERS=0, WARMUP=5)
OUT = f'{KWORK}/ft_out'
os.makedirs(OUT, exist_ok=True)
AD_MAP = {'[M+H]+': '[M+H]+', '[M+Na]+': '[M+Na]+', '[M+NH4]+': '[M+NH4]+', '[M+K]+': '[M+K]+',
          '[M-H2O+H]+': '[M-H2O+H]+', '[M-2H2O+H]+': '[M+H-2H2O]+', '[M-H]-': '[M-H]-',
          '[M+CH2O2-H]-': '[M+CHO2]-', '[M+Cl]-': '[M+Cl]-', '[M-H2O-H]-': '[M-H2O-H]-'}
METRICS = dict(cfg=CFG, evals=[])
N_BADFL = [0]                                                  # steps whose fragment loss was not finite (set to 0)


def log(*a):
    print(f'[{time.time() - T0:7.0f}s]', *a, flush=True)


def save_metrics():
    with open(f'{OUT}/metrics.json', 'w') as f:
        json.dump(METRICS, f, indent=1)


def find1(pat):
    r = sorted(glob.glob(f'{KIN}/**/' + pat, recursive=True), key=len)
    if not r:
        raise FileNotFoundError(pat)
    return r[0]


GL_PKG = os.path.dirname(find1('gl_runner.py'))
WHEELS = os.path.dirname(find1('rdkit-2025*.whl.ice'))
DATA = os.path.dirname(find1('train_items.parquet'))
log('GL_PKG', GL_PKG, 'WHEELS', WHEELS, 'DATA', DATA, 'CFG', CFG)
sys.path.insert(0, GL_PKG)
import gl_runner as GR
if SMOKE:                                    # local: current env (RDKit 2026, pure-python wheels on PYTHONPATH)
    GR.setup_env(types.SimpleNamespace(pkg=GL_PKG, site='none', wheels=None, any_rdkit=True), log)
else:
    GR.setup_env(types.SimpleNamespace(pkg=GL_PKG, site=f'{KWORK}/ice_site', wheels=WHEELS, any_rdkit=False), log)
import torch
import torch.nn.functional as F
import tempfile
import ms_pred.common.chem_utils as cu
cu.user_cache_dir = lambda name, *x, **k: os.path.join(tempfile.gettempdir(), 'ice_ms_pred_cache', name)
import ms_pred.common as common
from ms_pred.glacier import joint_model as GJM, dataset as GDS


def _hungarian(s, backend='pytorch', n1=None, n2=None, **kw):
    """= pygmtools.hungarian (absent here; the runner stubs it): 0/1 assignment maximising s per batch item, over the
    first n1 rows / n2 columns. Used by JointModel.frag_loss to pair predicted breakpoints with fragment labels."""
    from scipy.optimize import linear_sum_assignment
    sc = s.detach().float().cpu().numpy()
    out = np.zeros_like(sc)
    for b in range(sc.shape[0]):
        r_n = int(n1[b]) if n1 is not None else sc.shape[1]
        c_n = int(n2[b]) if n2 is not None else sc.shape[2]
        if r_n and c_n:
            ri, ci = linear_sum_assignment(np.nan_to_num(-sc[b, :r_n, :c_n], nan=1e6, posinf=1e6, neginf=-1e6))
            out[b, ri, ci] = 1.0
    return torch.from_numpy(out).to(device=s.device, dtype=s.dtype)


GJM.pygm = types.SimpleNamespace(hungarian=_hungarian)
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
random.seed(CFG['SEED']); np.random.seed(CFG['SEED']); torch.manual_seed(CFG['SEED'])
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
log('shm', os.popen('df -h /dev/shm 2>/dev/null | tail -1').read().strip(), 'cpus', os.cpu_count())
log('device', DEV, torch.cuda.get_device_name(0) if DEV == 'cuda' else '', 'torch', torch.__version__)
for a in AD_MAP.values():
    assert a in common.ion2onehot_pos and a in common.ion2mass, a


def load(ckpt):
    c = torch.load(ckpt, map_location='cpu', weights_only=True)
    sd = c['state_dict']
    hp = {k: v for k, v in dict(c['hyper_parameters']).items() if not str(k).startswith('_')}
    GR._align_onehot_tables(sd)
    m = GJM.JointModel(**hp)
    m.load_state_dict(sd, strict=True)
    m._predict_prepared = True            # predict_inten_frag_batch must not call freeze() on the training model
    return m.to(DEV), hp


BASE_CKPT = os.path.join(GL_PKG, 'ckpt', 'glacier.pt')
model, HP = load(find1(CFG['START']))                      # v3: continue from the v2 checkpoint
log('model params', sum(p.numel() for p in model.parameters()))


# ------------------------------------------------------------------------------------------------ evaluation --
def plan_of(spectra, adducts_ok, instr, ce_mode):
    """Spectra -> [(qm, qp, model adduct, instr token, ce float | tuple of ce)]."""
    out = []
    for sp in spectra:
        ad = AD_MAP.get(sp['adduct'])
        if ad is None or sp['adduct'] not in adducts_ok:
            continue
        qm, qp = GR.prep_spectrum(sp)
        if len(qm) == 0:
            continue
        ce = GR.ce_bucket(GR.spectrum_ce(sp))
        if not np.isfinite(ce):
            ce = tuple(GR.SUM_CE)
        elif ce_mode == 'each':
            ces = tuple(sorted({GR.ce_bucket(float(c)) for c in (sp.get('ce_ev') or [])}))
            if len(ces) > 1:
                ce = ces
        out.append((qm, qp, ad, instr, ce))
    return out


def jobs_of(plan, cands):
    J = set()
    for _, _, ad, ins, ce in plan:
        for c in cands:
            for e in (ce if isinstance(ce, tuple) else (ce,)):
                J.add((c, ad, ins, float(e)))
    return J


def score_of(plan, cands, cache):
    res = {}
    for c in cands:
        sims = []
        for qm, qp, ad, ins, ce in plan:
            if isinstance(ce, tuple):
                parts = [cache.get((c, ad, ins, float(e))) for e in ce]
                parts = [p for p in parts if p is not None]
                pr = GR.merge(parts) if len(parts) == len(ce) else None
            else:
                pr = cache.get((c, ad, ins, float(ce)))
            if pr is None:
                continue
            pm, pp = GR.prep_query(pr[0], pr[1], GR.FLOOR, GR.TOPK, GR.POWER, GR.ENTW)
            s = GR.entropy_sim(qm, qp, pm, pp, GR.TOL, GR.PPM)
            if np.isfinite(s):
                sims.append(s)
        res[c] = float(np.mean(sims)) if sims else None
    return res


def run_scoring(entries):
    """entries: [(key, plan, cands)] -> {key: {smiles: score | None}} with the current model (eval mode)."""
    model.eval()
    P = GR.Predictor(model, DEV, 32, lambda *a: None)
    out, J = {}, set()
    ok_entries = []
    for key, plan, cands in entries:
        cands = [c for c in dict.fromkeys(cands) if GR.smiles_ok(c)[0]]
        ok_entries.append((key, plan, cands))
        if plan:
            J |= jobs_of(plan, cands)
    t = time.time()
    with torch.no_grad():
        P.predict(J, float('inf'))
    for key, plan, cands in ok_entries:
        out[key] = score_of(plan, cands, P.cache) if plan else {c: None for c in cands}
    model.train()
    return out, dict(jobs=len(J), secs=round(time.time() - t, 1), fail=P.n_fail, feat_fail=P.n_feat_fail)


def _z(v):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.zeros_like(v)
    sd = v[ok].std(ddof=1)
    z = (v - v[ok].mean()) / sd if sd > 0 else np.zeros_like(v)
    z[~ok] = 0.0
    return z


def rr_of(scores, truth_ix):
    """reciprocal rank of truth; ties broken pessimistically."""
    s = np.asarray(scores, float)
    t = s[truth_ix]
    return 1.0 / (1 + int((s > t).sum() + (s[np.arange(len(s)) != truth_ix] == t).sum()))


PANEL = json.load(open(os.path.join(DATA, 'panel_eval.json')))
if SMOKE:
    PANEL = PANEL[:6]
LAMS = (0.0, 0.5, 1.0, 2.0)


def panel_eval(tag, adducts, instr, ce_mode):
    ents = []
    for m in PANEL:
        ents.append((m['mid'], plan_of(m['spectra'], adducts, instr, ce_mode), [c['smiles'] for c in m['cands']]))
    sc, st = run_scoring(ents)
    gl_rr, fused, n_cov, n_multi = [], {l: [] for l in LAMS}, 0, 0
    for m in PANEL:
        cs = m['cands']
        if len(cs) < 2:
            continue
        n_multi += 1
        ti = [i for i, c in enumerate(cs) if c['truth']][0]
        g = np.array([np.nan if sc[m['mid']].get(c['smiles']) is None else sc[m['mid']][c['smiles']] for c in cs])
        fp = np.array([c['fp'] for c in cs], float)
        if np.isfinite(g[ti]):
            n_cov += 1
            gg = np.where(np.isfinite(g), g, -1.0)
            gl_rr.append(rr_of(gg, ti))
        if np.isfinite(fp[ti]):
            fpz, gz = _z(fp), _z(g)
            for l in LAMS:
                fused[l].append(rr_of(fpz + l * gz, ti))
    r = dict(tag=tag, adducts='mh' if adducts == {'[M+H]+'} else 'all', instr=instr, ce_mode=ce_mode,
             n_multi=n_multi, n_cov=n_cov, gl_mrr=round(float(np.mean(gl_rr)), 4) if gl_rr else None,
             gl_top1=round(float(np.mean([x == 1.0 for x in gl_rr])), 4) if gl_rr else None,
             fused_mrr={str(l): round(float(np.mean(v)), 4) for l, v in fused.items()}, n_fused=len(fused[0.0]), **st)
    log('PANEL', json.dumps(r))
    METRICS['evals'].append(r); save_metrics()
    return r


ITEMS = pd.read_parquet(os.path.join(DATA, 'train_items.parquet'))
if 'instr' not in ITEMS:
    ITEMS['instr'] = 'TIMS'
if 'src' not in ITEMS:
    ITEMS['src'] = 'enveda'
DEC = pd.read_parquet(os.path.join(DATA, 'decoys.parquet')).set_index('sid')
_v = ITEMS[ITEMS.split == 'val'].sample(frac=1.0, random_state=1)
VAL = pd.concat([_v[_v.instr == 'TIMS'].head(CFG['VAL_N'] // 2), _v[_v.instr != 'TIMS'].head(CFG['VAL_N'] // 2)])
log('items', len(ITEMS), ITEMS.instr.value_counts().to_dict(), '| val', VAL.instr.value_counts().to_dict())


def val_eval(tag, tims_tok):
    ents = []
    for r in VAL.itertuples():
        if r.sid not in DEC.index:
            continue
        d = DEC.loc[r.sid]
        cands = [r.smiles] + list(d.hard) + list(d.rand)
        sp = dict(mz=list(map(float, r.mz)), it=list(map(float, r.it)), prec=float(r.prec))
        qm, qp = GR.prep_spectrum(sp)
        ce = r.ce if np.isfinite(r.ce) else 20.0
        tok = tims_tok if r.instr == 'TIMS' else r.instr
        ents.append(((r.Index, r.adduct, r.smiles, 'tims' if r.instr == 'TIMS' else 'lib'),
                     [(qm, qp, r.adduct, tok, float(ce))], cands))
    sc, st = run_scoring(ents)
    by = {}
    for (ix, ad, tsmi, grp), plan, cands in ents:
        s = sc[(ix, ad, tsmi, grp)]
        if s.get(tsmi) is None:
            continue
        cs = [c for c in dict.fromkeys(cands) if s.get(c) is not None]
        if len(cs) < 2:
            continue
        g = np.array([s[c] for c in cs])
        rr = rr_of(g, cs.index(tsmi))
        by.setdefault(f'{grp}:{ad}', []).append(rr); by.setdefault(f'{grp}:ALL', []).append(rr)
    r = dict(tag=tag, val={k: [len(v), round(float(np.mean(v)), 4), round(float(np.mean([x == 1 for x in v])), 4)]
                           for k, v in by.items()}, **st)
    log('VAL', json.dumps(r))
    METRICS['evals'].append(r); save_metrics()
    return r


MH, ALL = {'[M+H]+'}, set(AD_MAP)
try:
    panel_eval('start', MH, CFG['TIMS_TOKEN'], 'mean')    # the v2 checkpoint = reference for v3
    panel_eval('start', ALL, CFG['TIMS_TOKEN'], 'mean')
    val_eval('start', CFG['TIMS_TOKEN'])
except Exception:
    log('BASE EVAL FAILED', traceback.format_exc()[-3000:])
    METRICS['base_eval_error'] = traceback.format_exc()[-3000:]; save_metrics()

if CFG['MODE'] != 'train':
    log('MODE eval: done'); sys.exit(0)


# ----------------------------------------------------------------------------------------------- training -----
TP = GDS.TreeProcessor(pe_embed_k=model.pe_embed_k, root_encode='graphormer', embed_elem_group=model.embed_elem_group,
                       multi_hop_max_dist=model.multi_hop_max_dist)
TOK_IX = {t: common.instrument2onehot_pos[CFG['TIMS_TOKEN'] if t == 'TIMS' else t] for t in ('TIMS', 'Orbitrap', 'QTOF')}
TR = ITEMS[ITEMS.split == 'train'].reset_index(drop=True)
TR = TR[TR.sid.isin(DEC.index)].reset_index(drop=True)
MAG = pd.read_parquet(find1('magma.parquet')).drop_duplicates('row').set_index('row')
TR = TR[TR.row.isin(MAG.index)].reset_index(drop=True)
TR['canon'] = TR.row.map(MAG.canon); TR['frags'] = TR.row.map(MAG.frags)
TR = TR[TR.frags.map(len) > 0].reset_index(drop=True)
log('items with fragment labels', len(TR))
nh = {}
if SMOKE:                                  # smoke: both timsTOF and library rows
    TR = pd.concat([TR[TR.instr == 'TIMS'].head(24), TR[TR.instr != 'TIMS'].head(24)]).reset_index(drop=True)
for s in TR.smiles.unique():
    mm = Chem.MolFromSmiles(s)
    nh[s] = mm.GetNumHeavyAtoms() if mm is not None else 999
TR['nh'] = TR.smiles.map(nh)
TR = TR[TR.nh <= 63].reset_index(drop=True)          # v3: boundary_nodes packs atoms in 64-bit words
TR_ROWS = list(zip(TR.smiles.values, TR.adduct.values, TR.ce.values, TR.mz.values, TR.it.values, TR.sid.values,
                   TR.instr.values, TR.canon.values, TR.frags.values))
log('train items', len(TR), TR.adduct.value_counts().to_dict(), TR.instr.value_counts().to_dict(),
    'structures', TR.sid.nunique())


from collections import OrderedDict
_FC = OrderedDict()                     # per worker: canonical smiles -> adduct-independent features


def featurize(smi, adduct, ce, instr_ix, canon=None):
    c = canon or GR.canon(smi)            # v3 targets: the labelling SMILES as is (fragment bits refer to its atoms)
    if c is None:
        return None
    f = _FC.get(c)
    if f is None:
        tree = {'root_canonical_smiles': c, 'adduct': '[M+H]+', 'collision_energy': ce}
        f = TP.featurize_tree(tree, include_inten_targs=False, include_frag_targs=False)
        _FC[c] = f
        if len(_FC) > CFG['FEAT_CACHE']:
            _FC.popitem(last=False)
    else:
        _FC.move_to_end(c)
    f = dict(f)
    f['adduct_mass_shift'] = np.array([common.ion2mass[adduct], -common.ELECTRON_MASS if common.is_positive_adduct(adduct)
                                       else common.ELECTRON_MASS])          # the only adduct-dependent feature
    f['collision_energy'] = float(ce)
    it = {'name': '', 'adduct': common.ion2onehot_pos[adduct], 'precursor': 0.0, 'instrument': instr_ix}
    it.update(f)
    return it


class DS(torch.utils.data.Dataset):
    def __len__(self):
        return len(TR)

    def __getitem__(self, i):
        try:
            smi, adduct, ce, mz, it_, sid, instr, canon, frags = TR_ROWS[i]
            ce = float(ce) if np.isfinite(ce) else 20.0
            ix = TOK_IX[instr]
            t = featurize(smi, adduct, ce, ix, canon=canon)
            if t is None:
                return None
            n = t['masses'].shape[0]
            fr = [int(f) for f in frags]
            if not fr or max(fr) >> n:        # a bit beyond the atom count = atom order mismatch -> skip the item
                return None
            masks = torch.from_numpy(np.array([[(f >> a) & 1 for a in range(n)] for f in fr], dtype=bool))
            A = t['adj_matrix'] > 0                   # frag_loss codes the number of atoms just outside a fragment as one of
            bnd = ((masks.float() @ A.float()) > 0) & ~masks   # max_tree_depth + 1 = 4 classes: a fragment with 4+ such
            masks = masks[bnd.sum(1) <= 3]            # atoms crashed the GPU (device-side assert in one_hot) -> drop it
            if len(masks) == 0:
                return None
            t['frag_targs'] = masks
            t['inten_targs'] = np.stack([np.asarray(mz, np.float32), np.asarray(it_, np.float32)], 1)
            d = DEC.loc[sid]
            hard, rand = list(d.hard), list(d.rand)
            rng = random.Random(int(sid) * 1000003 + int(time.time() // 1800))   # same decoys for a structure's
            pick = rng.sample(hard, min(CFG['N_HARD'], len(hard)))                # items in one batch (cache hits)
            rest = [x for x in hard + rand if x not in pick]
            pick += rng.sample(rest, min(CFG['N_DEC'] - len(pick), len(rest)))
            decs = []
            for s in pick:
                try:
                    f = featurize(s, adduct, ce, ix)
                except Exception:
                    f = None
                if f is not None and f['masses'].shape[0] == t['masses'].shape[0]:
                    decs.append(f)
            return t, decs
        except Exception:
            return None


def collate(batch):
    batch = [b for b in batch if b is not None and b[1]]
    if not batch:
        return None
    targs = [b[0] for b in batch]
    decs = [d for b in batch for d in b[1]]
    nd = torch.LongTensor([len(b[1]) for b in batch])
    return GDS.IntenDataset.collate_fn(targs), GDS.IntenDataset.collate_fn(decs), nd


class BudgetSampler(torch.utils.data.Sampler):
    """Batches of similar heavy-atom count with sum over molecules of N^2 <= BUDGET (decoys have the same N)."""
    def __init__(self, nh, sid, is_lib, seed):
        self.nh, self.seed = np.asarray(nh), seed
        self.groups = list(pd.Series(np.arange(len(nh))).groupby(np.asarray(sid)).indices.values())
        lib = np.asarray(is_lib)
        self.groups += [g for g in self.groups if lib[g[0]]] * (CFG['LIB_REPEAT'] - 1)   # NP library structures x LIB_REPEAT

    def batches(self, ep):
        rng = np.random.default_rng(self.seed + ep)       # structures in random order, a structure's items adjacent
        idx = np.concatenate([self.groups[g] for g in rng.permutation(len(self.groups))])
        out = []
        for c0 in range(0, len(idx), 2048):
            ch = idx[c0:c0 + 2048]
            ch = ch[np.argsort(self.nh[ch], kind='stable')]
            cur, cost = [], 0
            for i in ch:
                ci = (1 + CFG['N_DEC']) * int(self.nh[i]) ** 2
                if cur and (cost + ci > CFG['BUDGET'] or (len(cur) + 1) * (1 + CFG['N_DEC']) > CFG['MAX_MOL_STEP']):
                    out.append(cur); cur, cost = [], 0
                cur.append(int(i)); cost += ci
            if cur:
                out.append(cur)
        return [out[i] for i in rng.permutation(len(out))]

    def __iter__(self):
        ep = 0
        while True:
            for b in self.batches(ep):
                yield b
            ep += 1

    def __len__(self):
        return 10 ** 9


def to_dev(b):
    return GR._batch_to_device(b, DEV)


def fwd(b, decoy):
    return model.forward(b['graphormer_input'], b['num_atoms'], b['adducts'], b['collision_engs'],
                         root_form_vecs=b['root_form_vecs'], masses=b['masses'],
                         adduct_mass_shifts=b['adduct_mass_shifts'], atom_form_vecs=b['atom_form_vecs'],
                         adj_matrices=b['adj_matrices'], atom_hs=b['atom_hs'], total_hs=b['total_hs'],
                         instruments=b['instruments'], include_magma=False, is_decoy=decoy)


for n, p in model.named_parameters():                       # v3: everything trains (fragment labels supervise the
    p.requires_grad = True                                  # breakpoint decoder)
params = [p for p in model.parameters() if p.requires_grad]
log('trainable params', sum(p.numel() for p in params))
opt = torch.optim.AdamW(params, lr=CFG['LR'], weight_decay=0.0)
loader = torch.utils.data.DataLoader(DS(), batch_sampler=BudgetSampler(TR.nh.values, TR.sid.values, (TR.instr != 'TIMS').values, CFG['SEED']),
                                     collate_fn=collate, num_workers=CFG['WORKERS'],
                                     prefetch_factor=2 if CFG['WORKERS'] else None,
                                     persistent_workers=CFG['WORKERS'] > 0)
train_s = CFG['TRAIN_MIN'] * 60
t_train0 = time.time(); t_eval = time.time()
step, seen, run = 0, 0, dict(loss=0.0, spec=0.0, contr=0.0, frag=0.0, acc=0.0, n=0)
best = (-1.0, None)


def save_ckpt(name):
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({'hyper_parameters': HP, 'state_dict': sd, 'source': f'casmi26 glacier_ft {name}', 'cfg': CFG},
               f'{OUT}/{name}.pt')


def periodic_eval(label):
    global best
    val_eval(label, CFG['TIMS_TOKEN'])
    panel_eval(label, MH, CFG['TIMS_TOKEN'], 'mean')
    p = panel_eval(label, ALL, CFG['TIMS_TOKEN'], 'mean')
    save_ckpt('last')
    key = p['fused_mrr']['1.0'] if p['fused_mrr'] else -1
    if key > best[0]:
        best = (key, label); save_ckpt('best')
    METRICS['best'] = best; save_metrics()


model.train()
B = 0
for batch in loader:
    if batch is None:
        continue
    el = time.time() - t_train0
    if el > train_s:
        break
    lr = CFG['LR'] * min(1.0, (step + 1) / CFG['WARMUP']) * 0.5 * (1 + math.cos(math.pi * min(1.0, el / train_s)))
    for g in opt.param_groups:
        g['lr'] = lr
    tb, db, nd = batch
    tb, db, nd = to_dev(tb), to_dev(db), nd.to(DEV)
    B = len(nd)
    try:
        tp_ = fwd(tb, False)
        to, bp = tp_['inten_pred_end_to_end']['output'], tp_['breakpoints_pred']
        L = model.frag_decoder_layers
        fl = sum(model.frag_loss(bp['frag_logits'][k], bp['frag_card_logits'][k], tb['frag_targs'], tb['num_frag_targs'],
                                 tb['num_atoms'], tb['adj_matrices']) * 0.9 ** (L - 1 - k) for k in range(L))
        if not torch.isfinite(fl):                    # a NaN fragment loss must not poison the step
            fl = torch.zeros((), device=DEV); N_BADFL[0] += 1
        tgt = tb['inten_targs']
        spec = model.cos_loss_sparse(to, tgt)['loss']
        dt = model.entropy_loss_sparse(to, tgt)['loss']
        do = fwd(db, True)['inten_pred_end_to_end']['output']
        dd = model.entropy_loss_sparse(do, tgt.repeat_interleave(nd, 0))['loss']
        K = int(nd.max())
        D = torch.full((B, 1 + K), float('inf'), device=DEV)
        D[:, 0] = dt
        rows = torch.repeat_interleave(torch.arange(B, device=DEV), nd)
        cols = 1 + torch.arange(len(dd), device=DEV) - torch.repeat_interleave(torch.cumsum(nd, 0) - nd, nd)
        D = D.index_put((rows, cols), dd)
        logits = -D / CFG['TAU']
        contr = F.cross_entropy(logits, torch.zeros(B, dtype=torch.long, device=DEV), reduction='none')
        loss = CFG['SPEC_W'] * spec.mean() + CFG['CONTR_W'] * contr.mean() + CFG['FRAG_W'] * fl
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, CFG['CLIP'])
        opt.step()
    except RuntimeError as e:
        if 'out of memory' in str(e).lower():
            log('OOM at batch of', B, 'items -> skip; budget', CFG['BUDGET'])
            opt.zero_grad(set_to_none=True); torch.cuda.empty_cache()
            CFG['BUDGET'] = int(CFG['BUDGET'] * 0.85)
            continue
        raise
    step += 1; seen += B
    run['loss'] += loss.item(); run['spec'] += spec.mean().item(); run['contr'] += contr.mean().item(); run['frag'] += float(fl)
    run['acc'] += (logits.argmax(1) == 0).float().mean().item(); run['n'] += 1
    if step % 200 == 0:
        k = run['n']
        log(f'step {step} items {seen} lr {lr:.2e} loss {run["loss"]/k:.4f} spec {run["spec"]/k:.4f} '
            f'contr {run["contr"]/k:.4f} frag {run["frag"]/k:.4f} top1 {run["acc"]/k:.3f} mem {torch.cuda.max_memory_allocated()/2**30:.1f}GB '
            f'{seen/max(el,1):.1f} it/s')
        METRICS.setdefault('train_log', []).append(dict(step=step, items=seen, lr=lr, **{x: run[x] / k for x in ('loss', 'spec', 'contr', 'frag', 'acc')}))
        run = dict(loss=0.0, spec=0.0, contr=0.0, frag=0.0, acc=0.0, n=0)
    if time.time() - t_eval > CFG['EVAL_EVERY_MIN'] * 60:
        periodic_eval(f'ft_step{step}')
        t_eval = time.time()

log('training done: steps', step, 'items', seen, '| non-finite fragment losses', N_BADFL[0]); METRICS['n_bad_frag_loss'] = N_BADFL[0]
periodic_eval(f'ft_final{step}')
panel_eval('ft_final', ALL, CFG['TIMS_TOKEN'], 'each')
panel_eval('ft_final_qtoftok', ALL, 'QTOF', 'mean')
METRICS['done'] = True; save_metrics()
import shutil
for d in (f'{KWORK}/ice_site', f'{KWORK}/gl_work'):
    shutil.rmtree(d, ignore_errors=True)
log('ALL DONE')
