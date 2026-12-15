"""Shared base for the r5 swapbench: bench_npc loading, baseline composite (leader + top-25),
and the swap cell's chem helpers (formula / metric key), ported from p531s cell_41._c2_chem.
Signals: sc = scores_neural_best_validation_model_npc.json (index 0 = 0-1 cosine, lib_max analog),
gl = scores_glacier_stock_bench_npc.json, pop = bench cands' pop.
Baseline composite = z(sc) + 1.0*z(gl) + 1.0*z(pop) within molecule (missing -> z 0), an_swap semantics.
"""
import hashlib
import json
import math
import os

import numpy as np

REPO = r'C:\Users\adity\Downloads\Enveda'
BENCH_DIR = os.path.join(REPO, 'work', 'r1bench')
C2_BAD = frozenset(('', 'C', 'CC', 'CCC'))

_CHEM = None


_KEY_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'keys_cache.json')


def chem():
    """The swap cell's _c2_chem: formula + tautomer-canonical InChIKey14, cached per SMILES (disk-backed)."""
    global _CHEM
    if _CHEM is not None:
        return _CHEM
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    te = rdMolStandardize.TautomerEnumerator()
    fc, kc = {}, {}
    if os.path.isfile(_KEY_CACHE):
        try:
            _d = json.load(open(_KEY_CACHE, encoding='utf-8'))
            fc.update(_d.get('f', {}))
            kc.update(_d.get('k', {}))
        except Exception:
            pass
    _dirty = [False]

    def _save():
        if not _dirty[0]:
            return
        _dirty[0] = False
        try:
            # merge with the on-disk cache (concurrent processes may have added keys meanwhile)
            merged_f, merged_k = dict(fc), dict(kc)
            if os.path.isfile(_KEY_CACHE):
                try:
                    _dsk = json.load(open(_KEY_CACHE, encoding='utf-8'))
                    for s, v in _dsk.get('f', {}).items():
                        merged_f.setdefault(s, v)
                    for s, v in _dsk.get('k', {}).items():
                        merged_k.setdefault(s, v)
                except Exception:
                    pass
            json.dump({'f': merged_f, 'k': merged_k}, open(_KEY_CACHE, 'w', encoding='utf-8'))
        except Exception:
            pass

    def formula(s):
        if s not in fc:
            try:
                m = Chem.MolFromSmiles(s) if s else None
                fc[s] = rdMolDescriptors.CalcMolFormula(m) if m is not None else None
            except Exception:
                fc[s] = None
            _dirty[0] = True
        return fc[s]

    def key(s):
        if s not in kc:
            try:
                m = Chem.MolFromSmiles(s) if s else None
                k = Chem.MolToInchiKey(te.Canonicalize(m))[:14] if m is not None else None
            except Exception:
                k = None
            kc[s] = k or None
            _dirty[0] = True
            if len(kc) % 2000 == 0:
                _save()
        return kc[s]
    _CHEM = (formula, key)
    return _CHEM


def load_bench():
    with open(os.path.join(BENCH_DIR, 'bench_npc.json'), encoding='utf-8') as f:
        return json.load(f)


def truth_smiles_of(m):
    """The bench truth = the candidate flagged truth:true; truth_smiles is a reference string that need not
    match any candidate textually (probe: MRR 0.008 if matched by string vs 0.65 by flag)."""
    for c in m['cands']:
        if c.get('truth'):
            return c['smiles']
    return m.get('truth_smiles')


def _z(vals):
    """z over the given raw values; missing (None/nan) -> 0.0; <2 finite or sd<1e-9 -> all 0 (an_swap/judge semantics)."""
    a = np.array([float(v) if v is not None and math.isfinite(float(v)) else np.nan for v in vals], dtype=np.float64)
    ok = np.isfinite(a)
    if ok.sum() < 2:
        return np.zeros(len(vals))
    sd = float(np.std(a[ok]))
    if sd < 1e-9:
        return np.zeros(len(vals))
    mu = float(np.mean(a[ok]))
    return np.where(ok, (a - mu) / sd, 0.0)


def load_signals():
    """sc (full 3-vector dict per cand), gl stock, gl ftA."""
    with open(os.path.join(BENCH_DIR, 'scores_neural_best_validation_model_npc.json'), encoding='utf-8') as f:
        sc = json.load(f)
    with open(os.path.join(BENCH_DIR, 'scores_glacier_stock_bench_npc.json'), encoding='utf-8') as f:
        gl = json.load(f)
    ftA_path = os.path.join(BENCH_DIR, 'scores_glacier_ftA_bench_npc.json')
    ftA = json.load(open(ftA_path, encoding='utf-8')) if os.path.isfile(ftA_path) else {}
    return sc, gl, ftA


def baseline_lists(bench, sc, gl, pop_weight=1.0):
    """Composite z(sc)+z(gl)+z(pop) per molecule -> dict mid -> dict(top25 list ordered best-first, leader, scores).
    sc vectors are keyed by candidate InChIKey14 (probe: 31/31 match, 0 smiles). Ties broken by smiles (NOT list
    index; the bench lists truth first). Truth may sit outside the top-25."""
    formula, key = chem()
    out = {}
    for m in bench:
        mid = m['mid']
        cands = m['cands']
        smis = list(dict.fromkeys(c['smiles'] for c in cands))
        k14 = {s: key(s) for s in smis}
        scd = {c['smiles']: c.get('pop') for c in cands}
        sc_mid = sc.get(mid) or {}
        sc_vec = {s: sc_mid.get(k14[s]) for s in smis}
        gl_d = gl.get(mid) or {}
        z_sc = _z([None if sc_vec[s] is None else sc_vec[s][0] for s in smis])
        z_gl = _z([gl_d.get(s) for s in smis])
        z_pop = _z([scd.get(s) for s in smis])
        fused = {s: float(a) + float(b) + pop_weight * float(c) for s, a, b, c in zip(smis, z_sc, z_gl, z_pop)}
        order = sorted(smis, key=lambda s: (-fused[s], s))
        top25 = order[:25]
        has_sc = any(sc_vec[s] is not None for s in smis)
        lib_max = max((float(sc_vec[s][0]) for s in smis if sc_vec[s] is not None), default=0.0)
        out[mid] = dict(top25=top25, leader=top25[0] if top25 else None, fused=fused, n_cands=len(smis),
                        has_sc=has_sc, has_gl=any(v is not None for v in gl_d.values()), lib_max=lib_max,
                        truth=truth_smiles_of(m), formula=m['formula'], spectra=m['spectra'])
    return out


def md5_half(mid):
    """Project-standard md5 fit/test split."""
    return 'fit' if int(hashlib.md5(str(mid).encode()).hexdigest(), 16) % 2 == 0 else 'test'
