"""RRK: whole-order LightGBM isomer reranker (hardbench model "c", feature-parity version) -- shared code.

This file is embedded VERBATIM (sha256-checked) in kaggle/nn480-rrk (cell "RRK") and imported by the offline
training / mock scripts in analysis/rrk, so the notebook and the bench compute every feature with the same code.

Per molecule, on the candidate list L (bench: top 20 of z(nn_ens)+0.5 z(pop); notebook: top 20 of the final list):
  neural      nn / nn_cos / nn_fp        sanpier best_validation_model.pt, mean over usable spectra (build_bench math)
              nn_ctrl / _cos / _fp       the bgunshui-recipe model (bench: control final_model.pt == best_validation;
                                         notebook: bgunshui/casmi26-scorer-v2-model final_model.pt)
              *_smax (max over spectra), nn_pos / nn_neg, nn_ctrl_pos / _neg (mean over positive / negative spectra)
  RR8         49 vendor features + frag_def / frag_base per spectrum (rr_features.py / frag_rescore.py, the 0.482
              notebook's code), aggregated mean / max / min (+ pos / neg means of 4); the 7 CAND_FEATURES as is
  pop         pool_lsid + pool_lpmid (pool row by chem.score_key); not in the pool -> tier value (notebook only)
  mass_ppm    (exact mass - target) / target * 1e6, target = median chem.neutral_mass over the molecule's spectra
  gl          stock GLACIER, one [M+H]+ spectrum (merged CE first, then most peaks), 'QTOF' token, merged-CE prediction
              per CE bucket (glacier_bench2.plan_each), entropy similarity
  list (L)    nn_ens20 = 0.5 z(nn) + 0.5 z(nn_ctrl) over L; leader = argmax z(nn_ens20) + 0.5 z(pop) over L;
              formula_lead20 / formula_share20 / tani_leader20 vs that leader; gl_rank, has_gl; every raw feature also
              minus its list mean (_c) and z-scored within the list (_z, pandas std ddof 1).
Dropped from the original model c (window-dependent, not reproducible inside the notebook): nn_ens (z over the 60-cap
window), formula_lead / formula_share / tani_leader (leader and shares over the 60-cap window); replaced by the *20
list versions above.
"""
import numpy as np
import pandas as pd

TEST_ADDUCTS = ("[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+",
                "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-")
SAN_ADDUCT = {'[M+CH2O2-H]-': '[M+FA-H]-', '[M-H2O+H]+': '[M+H-H2O]+'}       # sanpier kit spelling (build_bench)
MIN_RAW_PEAKS = 3                                                           # build_bench select: num_peaks >= 3
TOPK = 20

NN_COLS = ('nn', 'nn_cos', 'nn_fp', 'nn_ctrl', 'nn_ctrl_cos', 'nn_ctrl_fp')
POSNEG_COLS = ('expl_k2_lin', 'expl_k1_lin', 'frag_def', 'top5_k2', 'nn', 'nn_ctrl')
DROPPED = ('nn_ens', 'formula_lead', 'formula_share', 'tani_leader')
NEW_LIST = ('nn_ens20', 'formula_lead20', 'formula_share20', 'tani_leader20')


def rr_names(rf):
    """Per-spectrum RR8 column names (build_bench stage_rr8) and the aggregated spectrum features (train_rank)."""
    names = list(rf.FEATURE_NAMES) + ['frag_def', 'frag_base']
    spec = [c for c in names if c not in rf.CAND_FEATURES]
    return names, spec


def raw_features(rf):
    """model c raw feature order (train_rank.build_features -> eval_gl.build), DROPPED replaced in place by NEW_LIST."""
    _, spec = rr_names(rf)
    head = ['formula_lead20', 'formula_share20', 'nn', 'nn_cos', 'nn_fp', 'nn_ctrl', 'nn_ctrl_cos', 'nn_ctrl_fp',
            'nn_ens20', 'pop', 'mass_ppm', 'tani_leader20'] + list(rf.CAND_FEATURES)
    agg = [f'{c}_mean' for c in spec] + [f'{c}_max' for c in spec] + [f'{c}_min' for c in spec]
    agg += [f'{c}_smax' for c in NN_COLS]
    for tag in ('pos', 'neg'):
        agg += [f'{c}_{tag}' for c in POSNEG_COLS]
    return head + agg


def model_features(rf, use_gl=True):
    raw = raw_features(rf)
    f = raw + [x + '_c' for x in raw] + [x + '_z' for x in raw]
    if use_gl:
        f += ['gl', 'gl_c', 'gl_z', 'gl_rank', 'has_gl']
    return f


# ------------------------------------------------------------------------------------------------- spectra --------
def clean_spectra(rows):
    """rows: dicts with mz, it, prec, adduct, mode ('positive'/'negative'), ce_ev -> the bench's spectrum set
    (test adducts, >= 3 raw peaks), each with a running index 'spec'."""
    out = []
    for r in rows:
        mz = np.asarray(r['mz'], np.float64).ravel()
        it = np.asarray(r['it'], np.float64).ravel()
        if r['adduct'] not in TEST_ADDUCTS or len(mz) < MIN_RAW_PEAKS:
            continue
        ce = r.get('ce_ev')
        ce = np.asarray(ce if ce is not None else [], np.float64).ravel()
        out.append(dict(spec=len(out), mz=mz, it=it, prec=float(r['prec']), adduct=str(r['adduct']),
                        mode=str(r['mode']).lower(), ce_ev=ce))
    return out


def neural_per_spectrum(net, feat, cfg, spectra, smiles, torch, device='cpu', fp_cache=None):
    """build_bench stage_neural math for one model: per usable spectrum (sc, cos, fp) over the candidates.
    Returns (spec ids, SC, COS, FP) with arrays [n_usable, n_cand]; raises ValueError if no spectrum is usable or a
    candidate has no fingerprint."""
    fp_cache = {} if fp_cache is None else fp_cache
    rec, sidx = [], []
    for s in spectra:
        try:
            pk, n = feat.peaks(s['mz'], s['it'], s['prec'], cfg['max_peaks'])
            if n < cfg['min_peaks']:
                continue
            mt, ad = feat.metadata(s['prec'], SAN_ADDUCT.get(s['adduct'], s['adduct']), s['mode'], s['ce_ev'])
            rec.append((pk, n, mt, ad)); sidx.append(s['spec'])
        except (ValueError, TypeError):
            continue
    if not rec:
        raise ValueError('no usable spectrum for the neural scorer')
    fps = []
    for smi in smiles:
        if smi not in fp_cache:
            fp_cache[smi] = np.asarray(feat.structure(smi, 2048)[-1], np.float32)
        fps.append(fp_cache[smi])
    F = torch.tensor(np.stack(fps), dtype=torch.float32, device=device)
    with torch.inference_mode():
        Mz = net.encode_molecules(F)
        Z, Pp = net.encode_spectra(torch.tensor(np.stack([r[0] for r in rec]), device=device),
                                   torch.tensor([r[1] for r in rec], device=device),
                                   torch.tensor(np.stack([r[2] for r in rec]), device=device),
                                   torch.tensor([r[3] for r in rec], device=device))
        cos = (Z @ Mz.T).float().cpu().numpy()
        fp = (Pp @ F.T / cfg['fp_bits']).float().cpu().numpy()
    sc = cos / cfg['temperature'] + cfg['fp_score_weight'] * fp
    return sidx, sc, cos, fp


def rr8_per_spectrum(rf, frag, spectra, smiles, cache, fcache):
    """build_bench _rr_job per-spectrum rows: [n_spec, n_cand, len(names)]."""
    names, _ = rr_names(rf)
    out = np.full((len(spectra), len(smiles), len(names)), np.nan)
    for i, s in enumerate(spectra):
        sd = dict(mz=s['mz'], it=s['it'], prec=s['prec'], adduct=s['adduct'], mode=1 if s['mode'] == 'positive' else -1)
        X = rf.features_for_list([sd], smiles, cache)
        f1 = frag.score_molecule([sd], smiles, cfg=None, cache=fcache)
        f2 = frag.score_molecule([sd], smiles, cfg=frag.BASELINE_CFG, cache=fcache)
        out[i, :, :rf.N_FEATURES] = X
        out[i, :, rf.N_FEATURES] = [np.nan if a is None else float(a) for a in f1]
        out[i, :, rf.N_FEATURES + 1] = [np.nan if b is None else float(b) for b in f2]
    return out


def aggregate(rf, spectra, smiles, rr, neur):
    """Per-candidate raw features (train_rank.build_features aggregation). rr from rr8_per_spectrum; neur =
    {'nn': (sidx, SC, COS, FP), 'nn_ctrl': (...)}. Returns a DataFrame (one row per candidate, list order)."""
    names, spec = rr_names(rf)
    nspec, ncand = len(spectra), len(smiles)
    cols = {}
    per = {n: rr[:, :, j] for j, n in enumerate(names)}            # [n_spec, n_cand]
    for tag, (sidx, SC, COS, FP) in neur.items():
        for suf, A in (('', SC), ('_cos', COS), ('_fp', FP)):
            full = np.full((nspec, ncand), np.nan)
            full[np.asarray(sidx, int)] = A
            per[tag + suf] = full
            cols[tag + suf] = A.mean(0)                                # mean over usable spectra (= bench nn)
    with np.errstate(all='ignore'):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            for c in spec:
                cols[c + '_mean'] = np.nanmean(per[c], 0)
                cols[c + '_max'] = np.nanmax(per[c], 0)
                cols[c + '_min'] = np.nanmin(per[c], 0)
            for c in NN_COLS:
                cols[c + '_smax'] = np.nanmax(per[c], 0)
            pos = np.array([s['mode'] == 'positive' for s in spectra])
            for flag, tag in ((True, 'pos'), (False, 'neg')):
                sel = pos == flag
                for c in POSNEG_COLS:
                    cols[f'{c}_{tag}'] = np.nanmean(per[c][sel], 0) if sel.any() else np.full(ncand, np.nan)
    for j, c in enumerate(rf.CAND_FEATURES):                            # spectrum-independent: first spectrum's row
        k = names.index(c)
        cols[c] = rr[0, :, k] if nspec else np.full(ncand, np.nan)
    return pd.DataFrame(cols)


# ------------------------------------------------------------------------------------------------- GLACIER --------
def ce_buckets(v):
    return {float(np.round(float(c) / 5.0) * 5.0) for c in (v if v is not None else [])}


def gl_spectrum(spectra):
    """make_bench: the molecule's [M+H]+ spectrum with >= 2 CE buckets first, then the most peaks (stable)."""
    best, key = None, None
    for s in spectra:
        if s['adduct'] != '[M+H]+':
            continue
        k = (int(len(ce_buckets(s['ce_ev'])) >= 2), len(s['mz']))
        if key is None or k > key:
            best, key = s, k
    return best


# GLACIER driver run in its own process next to the attached gl_runner.py: the stock runner with molecule_plan /
# molecule_jobs / score_molecule replaced by glacier_bench2.plan_each + panel_glacier.score_panel (bench definition).
GL_DRIVER = r'''
import sys, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])
import gl_runner as GR

def plan(mol):
    out = []
    for sp in mol.get('spectra') or []:
        if sp.get('adduct') != '[M+H]+':
            continue
        qm, qp = GR.prep_spectrum(sp)
        if len(qm) == 0:
            continue
        ces = tuple(sorted({GR.ce_bucket(float(c)) for c in (sp.get('ce_ev') or [])}))
        if len(ces) > 1:
            ce = ces
        else:
            ce = GR.ce_bucket(GR.spectrum_ce(sp))
            if not np.isfinite(ce):
                ce = tuple(GR.SUM_CE)
        out.append((qm, qp, '[M+H]+', 'QTOF', ce))
    return out

def jobs(plan_, cands):
    J = set()
    for _, _, ad, ins, ce in plan_:
        for c in cands:
            for e in (ce if isinstance(ce, tuple) else (ce,)):
                J.add((c, ad, ins, float(e)))
    return J

def score(plan_, cands, cache):
    res = {}
    for c in cands:
        sims = []
        for qm, qp, ad, ins, ce in plan_:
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

GR.molecule_plan, GR.molecule_jobs, GR.score_molecule = plan, jobs, score
sys.exit(GR.main([sys.argv[1]] + sys.argv[2:]))
'''


def gl_item(mid, spectra, smiles):
    s = gl_spectrum(spectra)
    if s is None:
        return None
    sp = dict(adduct='[M+H]+', mode='positive', mz=[float(x) for x in s['mz']], it=[float(x) for x in s['it']],
              prec=float(s['prec']), ce_ev=[float(x) for x in s['ce_ev']], instr='QTOF')
    return dict(mid=str(mid), spectra=[sp], cands=list(smiles))


# --------------------------------------------------------------------------------------------- list features ------
def _z0(v):
    v = np.asarray(v, float)
    s = v.std()
    return (v - v.mean()) / s if s > 1e-12 else np.zeros_like(v)


def tanimoto(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def list_features(D, fps, rf, use_gl=True):
    """D: candidate rows grouped by 'mid' (list order inside a molecule) with the per-candidate raw columns, 'formula'
    and 'gl' (NaN = no GLACIER score); fps: bool array [len(D), 2048] (sanpier fingerprint bits) aligned with D's
    rows. Adds NEW_LIST, gl_rank, has_gl and the _c / _z copies; returns (D, feature names)."""
    D = D.reset_index(drop=True).copy()
    for c in NEW_LIST:
        D[c] = np.nan
    for mid, idx in D.groupby('mid', sort=False).indices.items():
        g = D.loc[idx]
        ens = 0.5 * _z0(g.nn.values) + 0.5 * _z0(g.nn_ctrl.values)
        base = _z0(ens) + 0.5 * _z0(g['pop'].values)
        lead = int(np.argmax(base))
        form = g.formula.astype(str).values
        D.loc[idx, 'nn_ens20'] = ens
        D.loc[idx, 'formula_lead20'] = (form == form[lead]).astype(float)
        D.loc[idx, 'formula_share20'] = [float((form == f).sum()) / len(form) for f in form]
        D.loc[idx, 'tani_leader20'] = [tanimoto(fps[i], fps[idx[lead]]) for i in idx]
    raw = raw_features(rf) + (['gl'] if use_gl else [])
    if use_gl:
        D['gl'] = D['gl'].astype(float)
        D['has_gl'] = D.groupby('mid', sort=False).gl.transform(lambda v: float(v.notna().sum() >= 2))
        D['gl_rank'] = D.groupby('mid', sort=False).gl.rank(ascending=False, pct=True)
    grp = D.groupby('mid', sort=False)[raw]
    mu, sd = grp.transform('mean'), grp.transform('std')
    Dc = (D[raw] - mu).add_suffix('_c')
    Dz = ((D[raw] - mu) / (sd + 1e-9)).add_suffix('_z')
    D = pd.concat([D.drop(columns=[c for c in list(Dc.columns) + list(Dz.columns) if c in D]), Dc, Dz], axis=1)
    return D, model_features(rf, use_gl)


# ------------------------------------------------------------------------------------- LightGBM text evaluator ----
class NumpyGBM:
    """Pure-numpy evaluator of a LightGBM text model (numerical splits only), used when lightgbm is missing and as a
    cross-check of the Booster."""

    def __init__(self, text):
        self.trees = []
        blocks = text.split('\nTree=')[1:]
        for b in blocks:
            kv = {}
            for line in b.split('\n'):
                if '=' in line:
                    k, v = line.split('=', 1)
                    kv[k.strip()] = v.strip()
                if line.startswith('end of trees'):
                    break
            nl = int(kv['num_leaves'])
            leaf = np.array(kv['leaf_value'].split(), float)
            if nl == 1:
                self.trees.append((None, leaf)); continue
            t = dict(f=np.array(kv['split_feature'].split(), int), th=np.array(kv['threshold'].split(), float),
                     dt=np.array(kv['decision_type'].split(), int), l=np.array(kv['left_child'].split(), int),
                     r=np.array(kv['right_child'].split(), int))
            if 'cat_boundaries' in kv or (t['dt'] & 1).any():
                raise ValueError('categorical splits are not supported')
            self.trees.append((t, leaf))

    def predict(self, X):
        X = np.asarray(X, np.float64)
        out = np.zeros(len(X))
        rows = np.arange(len(X))
        for t, leaf in self.trees:
            if t is None:
                out += leaf[0]; continue
            node = np.zeros(len(X), int)
            act = node >= 0
            while act.any():
                r, n = rows[act], node[act]
                v = X[r, t['f'][n]].copy(); dt = t['dt'][n]
                dl = (dt & 2) > 0; miss = (dt >> 2) & 3                       # missing type: 0 none, 1 zero, 2 nan
                isn = np.isnan(v)
                v[isn & (miss != 2)] = 0.0                                    # LightGBM: NaN -> 0 unless missing=NaN
                use_def = ((miss == 2) & isn) | ((miss == 1) & (np.abs(v) <= 1e-35))
                with np.errstate(invalid='ignore'):
                    left = np.where(use_def, dl, v <= t['th'][n])
                node[act] = np.where(left, t['l'][n], t['r'][n])
                act = node >= 0
            out += leaf[~node]
        return out
