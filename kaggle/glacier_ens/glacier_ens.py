# casmi26 GLACIER ensemble eval (base / ft v1 / ft v2 on the timsTOF panel). Reuses the fine-tune v2 script header.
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
           LR=3e-5, WARMUP=300, TRAIN_MIN=300.0, BUDGET=80000, N_DEC=7, N_HARD=4, TAU=0.05, SPEC_W=1.0, CONTR_W=1.0,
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
model, HP = load(BASE_CKPT)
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


def panel_scores(adducts, instr):
    ents = [(m['mid'], plan_of(m['spectra'], adducts, instr, 'mean'), [c['smiles'] for c in m['cands']]) for m in PANEL]
    return run_scoring(ents)[0]


def panel_metrics(tag, sc):
    gl_rr, fused, n_cov = [], {l: [] for l in LAMS}, 0
    for m in PANEL:
        cs = m['cands']
        if len(cs) < 2:
            continue
        ti = [i for i, c in enumerate(cs) if c['truth']][0]
        d = sc.get(m['mid'], {})
        g = np.array([np.nan if d.get(c['smiles']) is None else d[c['smiles']] for c in cs], float)
        fp = np.array([c['fp'] for c in cs], float)
        if np.isfinite(g[ti]):
            n_cov += 1
            gl_rr.append(rr_of(np.where(np.isfinite(g), g, -1e9), ti))
        if np.isfinite(fp[ti]):
            fpz, gz = _z(fp), _z(g)
            for l in LAMS:
                fused[l].append(rr_of(fpz + l * gz, ti))
    r = dict(tag=tag, n_cov=n_cov, gl_mrr=round(float(np.mean(gl_rr)), 4) if gl_rr else None,
             fused_mrr={str(l): round(float(np.mean(v)), 4) for l, v in fused.items()}, n_fused=len(fused[0.0]))
    log('ENS', json.dumps(r))
    METRICS['evals'].append(r); save_metrics()
    return r


def _zn(v):
    """z over finite entries; missing stay NaN (unlike _z, which fills 0 for fusion)."""
    v = np.asarray(v, float); ok = np.isfinite(v); out = np.full(len(v), np.nan)
    if ok.sum() >= 2 and v[ok].std(ddof=1) > 0:
        out[ok] = (v[ok] - v[ok].mean()) / v[ok].std(ddof=1)
    elif ok.sum() >= 1:
        out[ok] = 0.0
    return out


def combine(dicts, ws, mode='raw'):
    """per candidate weighted mean over the models that scored it; mode 'z' = mean of per-molecule z-scores."""
    out = {}
    for mid in set().union(*[d.keys() for d in dicts]):
        keys = sorted(set().union(*[d.get(mid, {}).keys() for d in dicts]))
        cols = []
        for d in dicts:
            v = np.array([np.nan if d.get(mid, {}).get(c) is None else d[mid][c] for c in keys], float)
            cols.append(_zn(v) if mode == 'z' else v)
        M = np.vstack(cols); W = np.asarray(ws, float)[:, None] * np.isfinite(M)
        num = np.nansum(np.where(np.isfinite(M), M, 0.0) * W, 0); den = W.sum(0)
        out[mid] = {c: (float(num[i] / den[i]) if den[i] > 0 else None) for i, c in enumerate(keys)}
    return out


try:
    S = {}
    S['base_mh'] = panel_scores(MH, 'QTOF')
    panel_metrics('base_mh', S['base_mh'])
    model, _ = load(find1('casmi26-glacier-ft2/ft_out/best.pt'))
    S['ft2_all'] = panel_scores(ALL, 'Unknown')
    panel_metrics('ft2_all', S['ft2_all'])
    S['ft2_mh'] = panel_scores(MH, 'Unknown')
    panel_metrics('ft2_mh', S['ft2_mh'])
    model, _ = load(find1('casmi26-glacier-ft/ft_out/best.pt'))
    S['ft1_all'] = panel_scores(ALL, 'QTOF')
    panel_metrics('ft1_all', S['ft1_all'])
    for tag, keys, ws, mode in [('ens_base+ft2all_raw', ['base_mh', 'ft2_all'], [1, 1], 'raw'),
                                ('ens_base+ft2all_z', ['base_mh', 'ft2_all'], [1, 1], 'z'),
                                ('ens_base+ft2mh_raw', ['base_mh', 'ft2_mh'], [1, 1], 'raw'),
                                ('ens_ft1all+ft2all_raw', ['ft1_all', 'ft2_all'], [1, 1], 'raw'),
                                ('ens_base+ft1all+ft2all_raw', ['base_mh', 'ft1_all', 'ft2_all'], [1, 1, 1], 'raw'),
                                ('ens_base1+ft2all2_raw', ['base_mh', 'ft2_all'], [1, 2], 'raw')]:
        panel_metrics(tag, combine([S[k] for k in keys], ws, mode))
except Exception:
    log('ENS FAILED', traceback.format_exc()[-3000:])
    METRICS['ens_error'] = traceback.format_exc()[-3000:]; save_metrics()
log('ALL DONE')
sys.exit(0)
