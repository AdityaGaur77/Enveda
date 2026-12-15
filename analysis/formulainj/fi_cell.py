'''FI - same-formula candidate injection into Engine 1's PRE-RANKING candidate list.

Inserted as one code cell between `f37` ("Engine 1 - models and rankers") and `f39` ("Engine 1 - candidate lists") of
the pinned 0.465 notebook, so it shares that notebook's state (V, chem, COMP, NB_T0, mols) and nothing else.
It never writes submission.csv; it changes what f39's ranker is allowed to choose from.

Once per run it
  * rebuilds the exact molecular formula of every test molecule the way kaggle/p500/formula_cell.py does: join each
    test spectrum to its enveda-180 duplicate row on (precursor_mz 4 dp, adduct, num_peaks, base_peak_intensity),
    check that the duplicate's formula reproduces the observed precursor under the observed adduct to < FI_PPM, and
    accept the molecule only when the formula is unambiguous and every matched spectrum agrees;
  * for each accepted molecule takes the distinct enveda-180 structures with that formula, minus the duplicate's own
    structure, pre-ranks them by maximum Tanimoto to the candidates Engine 1 already holds for that molecule, and
    keeps the best FI_N;
  * wraps V.E.candidates so those structures are appended to the candidate array as generated-style rows BEFORE f39
    calls rank_score: they are scored by the incumbent ranker and compete for the 25 slots on the same footing.

Two extra lines in f39 are required (see analysis/formulainj/REGISTER.md): the v19 pool-popularity block must stop
hoisting every pid<0 candidate to the front of the list, and it must call FI_NOTE() after it stores BASE[mid].
Without those two lines this cell is inert by construction: it patches candidates() but f39 would then dump every
injected row into ranks 1..N.

Rails
  FI_ON=0            byte-identical no-op (no table is built, candidates() is not wrapped)
  FI_DRY=1           build the table and audit it, but do not wrap candidates() (a pre-flight, ~100 s)
  FI_N               cap on injected structures per molecule
  FI_CAP_S>0         stop injecting FI_CAP_S seconds after this cell starts; later molecules keep the incumbent list
  any exception      V.E.candidates stays unwrapped, fi_audit.json records status=error, the pipeline runs unpatched
'''
import os
import sys
import json
import time
import glob as _gl
import dataclasses
import traceback

import numpy as np
import pandas as pd

FI_ON = os.environ.get('FI_ON', '1') == '1'
FI_DRY = os.environ.get('FI_DRY', '0') == '1'
FI_N = max(0, min(200, int(os.environ.get('FI_N', '40'))))
FI_CAP_S = float(os.environ.get('FI_CAP_S', '0') or 0)
FI_PPM = 5.0
FI_MAX_SCAN = 512                      # candidates used for the cheap Tanimoto pre-rank

FI_ADD = {'[M+H]+': 1.007276466, '[M-H]-': -1.007276466, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823,
          '[M+K]+': 38.963158, '[M+CH2O2-H]-': 46.00548 - 1.007276466, '[M+Cl]-': 34.969402}
FI_KEY = ('k', 'adduct', 'num_peaks', 'base_peak_intensity')
FI_KEY_WIDE = ('k', 'adduct', 'num_peaks')

FI_KEYS = set()                        # score keys injected for the molecule currently being ranked
FI_MATES = {}                          # exact target mass -> [mate dict]
FI_MATES_R = {}                        # round(target, 3) -> same list (fallback if the float drifts)
FI_STATE = dict(status='init', on=FI_ON, dry=FI_DRY, n_mates=0, n_accepted=0, n_with_mates=0,
                n_injected=0, n_top25=0, n_top1=0, budget_stop=0, errors=[],
                molecules={}, elapsed_s=0.0, t_ref='FI_T0')
FI_T0 = time.time()


def _fi_find(pattern):
    hits = sorted(_gl.glob(f'{COMP}/**/{pattern}', recursive=True), key=len)
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


def _fi_rdkit():
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    return Chem, rdMolDescriptors


def _fi_fragmod():
    """The engine's own fragmenter: casmi.engine imports `casmi.frag as fragmod` (engine.py:20)."""
    m = globals().get('fragmod')
    if m is not None and hasattr(m, 'fragments_for_smiles'):
        return m
    eng = sys.modules.get('casmi.engine')
    if eng is not None and hasattr(eng, 'fragmod'):
        return eng.fragmod
    from casmi import frag as _frag
    return _frag


def _fi_formula_table(ids=None):
    """molecule_id -> (formula, decoy inchikey set, target neutral mass); only unambiguous, ppm-confirmed molecules."""
    Chem, rmd = _fi_rdkit()
    te = pd.read_parquet(_fi_find('test.parquet'),
                         columns=['molecule_id', 'spectrum_id', 'adduct', 'precursor_mz', 'ms2_mzs',
                                  'base_peak_intensity'])
    te['molecule_id'] = te.molecule_id.astype(str)
    if ids is not None:
        te = te[te.molecule_id.isin(ids)].copy()
    te['num_peaks'] = te.ms2_mzs.map(len)
    te['k'] = te.precursor_mz.astype(float).round(4)
    te['base_peak_intensity'] = te.base_peak_intensity.astype(float).fillna(-1.0)
    te['nm'] = chem.neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.values)
    tr = pd.read_parquet(_fi_find('train.parquet'),
                         columns=['ingest_lib', 'normalized_smiles', 'inchikey14', 'precursor_mz', 'adduct',
                                  'num_peaks', 'base_peak_intensity'],
                         filters=[('ingest_lib', '==', 'enveda-180')])
    tr = tr[tr.ingest_lib.astype(str) == 'enveda-180']
    if not len(tr):
        raise RuntimeError('no enveda-180 rows in train.parquet')
    tr = tr.assign(k=tr.precursor_mz.astype(float).round(4),
                   base_peak_intensity=tr.base_peak_intensity.astype(float).fillna(-1.0))
    tr = tr[['normalized_smiles', 'inchikey14', 'num_peaks', 'k', 'adduct', 'base_peak_intensity']]

    hit = te.merge(tr[list(FI_KEY) + ['normalized_smiles', 'inchikey14']], on=list(FI_KEY), how='left')
    miss = te[~te.spectrum_id.isin(set(hit.spectrum_id[hit.normalized_smiles.notna()]))]
    if len(miss):
        wide = miss.merge(tr[list(FI_KEY_WIDE) + ['normalized_smiles', 'inchikey14']], on=list(FI_KEY_WIDE), how='left')
        hit = pd.concat([hit, wide[hit.columns.tolist()]], ignore_index=True)
    hit = hit[hit.normalized_smiles.notna()].copy()

    form, mass, bad = {}, {}, 0
    for smi in pd.unique(hit.normalized_smiles.astype(str)):
        try:
            mol = Chem.MolFromSmiles(smi)
            form[smi] = rmd.CalcMolFormula(mol) if mol is not None else None
            mass[smi] = rmd.CalcExactMolWt(mol) if mol is not None else None
        except Exception:
            form[smi], mass[smi] = None, None
        bad += form[smi] is None
    FI_STATE['structures'] = len(form)
    FI_STATE['structures_unparsed'] = int(bad)
    assert bad <= 0.05 * max(1, len(form)), ('rdkit parsed almost nothing', bad, len(form))

    hit['formula'] = hit.normalized_smiles.astype(str).map(form)
    hit['mass'] = hit.normalized_smiles.astype(str).map(mass)
    add = hit.adduct.map(FI_ADD).astype(float)
    num, den = hit.precursor_mz.astype(float) - (hit.mass + add), (hit.mass + add)
    ok = add.notna().values & hit.formula.notna().values & np.isfinite(den).values
    with np.errstate(invalid='ignore', divide='ignore'):
        hit['ppm'] = np.where(ok, num / den * 1e6, np.inf)
    hit = hit[np.isfinite(hit.ppm)]

    acc, rej = {}, {}
    for mid, g in hit.groupby('molecule_id', sort=False):
        close = g[np.abs(g.ppm) < FI_PPM]
        if not len(close):
            rej[mid] = 'ppm>=%g' % FI_PPM
            continue
        fs = set(close.formula.dropna())
        if len(fs) != 1:
            rej[mid] = 'ambiguous_formula:%d' % len(fs)
            continue
        if close.spectrum_id.nunique() != g.spectrum_id.nunique():
            rej[mid] = 'partial_spectrum_agreement'
            continue
        nms = g.nm.values[np.isfinite(g.nm.values)]
        if not len(nms):
            rej[mid] = 'no_neutral_mass'
            continue
        acc[mid] = (fs.pop(), set(g.inchikey14), float(np.median(nms)))
    FI_STATE['n_accepted'] = len(acc)
    FI_STATE['rejected'] = rej
    return acc


def _fi_universe():
    """formula -> [(smiles, inchikey14)] over the distinct enveda-180 structures (parsed once)."""
    Chem, rmd = _fi_rdkit()
    tr = pd.read_parquet(_fi_find('train.parquet'), columns=['ingest_lib', 'normalized_smiles', 'inchikey14'],
                         filters=[('ingest_lib', '==', 'enveda-180')])
    tr = tr[tr.ingest_lib.astype(str) == 'enveda-180']
    uni = {}
    for smi, ik in tr.drop_duplicates('normalized_smiles')[['normalized_smiles', 'inchikey14']].itertuples(index=False):
        try:
            mol = Chem.MolFromSmiles(smi)
            f = rmd.CalcMolFormula(mol) if mol is not None else None
        except Exception:
            f = None
        if f:
            uni.setdefault(f, []).append((str(smi), str(ik)))
    return uni


def _fi_pack(smiles, bits):
    """The dict Engine.generate() emits, with the spectrum-derived generated fields at their 'no evidence' zeros."""
    std = chem.standardize_smiles(smiles)
    if std is None:
        return None
    key = chem.score_key(std)
    p = chem.mol_props(std)
    if key is None or p is None:
        return None
    fp = chem.raw_fingerprint(std)
    if fp is None:
        return None
    return dict(smiles=std, key=key, formula=p[0], mass=float(p[1]), n_heavy=int(p[2]),
                fp=fp[bits].astype(np.float32), frags=None, sim=0.0, steps=0.0, tan=0.0)


def _fi_tani(fp, ref):
    """max Tanimoto of one fingerprint against a (k, nbits) block - the cheap pre-rank."""
    if ref is None or not len(ref):
        return 0.0
    a = np.asarray(fp, np.float32)[None, :]
    b = np.asarray(ref, np.float32)
    inter = a @ b.T
    den = a.sum(1)[:, None] + b.sum(1)[None, :] - inter
    return float((inter / (den + 1e-9)).max())


def _fi_for_target(target, C):
    """Top-FI_N mate dicts for this target mass, minus anything the engine already holds."""
    mates = FI_MATES.get(float(target)) or FI_MATES_R.get(round(float(target), 3)) or []
    if not mates or FI_N <= 0:
        return []
    have = set(C.key)
    fresh = [m for m in mates if m['key'] not in have]
    if not fresh:
        return []
    ref = np.asarray(C.fp[:FI_MAX_SCAN], np.float32) if len(C.pid) else None
    fresh = [dict(m, tan=_fi_tani(m['fp'], ref)) for m in fresh]
    fresh.sort(key=lambda m: (-m['tan'], m['key']))
    frag = None
    out = []
    for m in fresh:
        if len(out) >= FI_N:
            break
        try:
            if frag is None:
                frag = _fi_fragmod()
            out.append(dict(m, frags=frag.fragments_for_smiles(m['smiles'])))
        except Exception as exc:
            FI_STATE['errors'].append(dict(where='frags', molecule=m['key'], error=repr(exc)[:200]))
    return out


def _fi_extend(C, mates):
    """Append generated-style rows to the incumbent Cands; every field stays index-aligned."""
    m = len(mates)
    return dataclasses.replace(
        C,
        pid=np.concatenate([C.pid, np.full(m, -1)]).astype(np.int64),
        key=list(C.key) + [x['key'] for x in mates],
        smiles=list(C.smiles) + [x['smiles'] for x in mates],
        formula=list(C.formula) + [x['formula'] for x in mates],
        mass=np.concatenate([C.mass, [x['mass'] for x in mates]]).astype(np.float64),
        n_heavy=np.concatenate([C.n_heavy, [x['n_heavy'] for x in mates]]).astype(np.int32),
        train_sid=np.concatenate([C.train_sid, np.full(m, -1)]).astype(np.int64),
        fp=np.concatenate([C.fp, np.stack([x['fp'] for x in mates])]).astype(np.float32),
        frags=list(C.frags) + [x['frags'] for x in mates],
        is_gen=np.concatenate([C.is_gen, np.ones(m)]).astype(np.float32),
        gen_sim=np.concatenate([C.gen_sim, np.zeros(m)]).astype(np.float32),
        gen_steps=np.concatenate([C.gen_steps, np.zeros(m)]).astype(np.float32),
        gen_tan=np.concatenate([C.gen_tan, [x['tan'] for x in mates]]).astype(np.float32),
    )


def _fi_budget_left():
    """FI_CAP_S counts from install: the frozen scope starts empty, so there is no NB_T0 in this process."""
    if FI_CAP_S <= 0:
        return True
    return (time.time() - FI_T0) < FI_CAP_S


def _fi_wrap(orig):
    def wrapped(target, drop_pid=-1, generated=None):
        FI_KEYS.clear()
        if not _fi_budget_left():
            FI_STATE['budget_stop'] += 1
            return orig(target, drop_pid, generated)
        C = orig(target, drop_pid, generated)
        try:
            mates = _fi_for_target(target, C)
            if not mates:
                return C
            FI_KEYS.update(m['key'] for m in mates)
            FI_STATE['n_injected'] += len(mates)
            return _fi_extend(C, mates)
        except Exception as exc:
            FI_KEYS.clear()
            FI_STATE['errors'].append(dict(where='candidates', target=float(target), error=repr(exc)[:300]))
            return C
    return wrapped


def _fi_note(mid, keys):
    """Called from f39 after BASE[mid] is stored: which injected structures survived into the final 25."""
    if not FI_ON or FI_DRY:
        return
    try:
        top = list(keys)[:25]
        hits = [k for k in top if k in FI_KEYS]
        st = FI_STATE['molecules'].setdefault(str(mid), {})
        st.update(n_injected=len(FI_KEYS), n_top25=len(hits), injected_top1=bool(top) and top[0] in FI_KEYS,
                  best_injected_rank=next((i + 1 for i, k in enumerate(top) if k in FI_KEYS), 0),
                  list_len=len(keys))
        FI_STATE['n_top25'] = sum(v.get('n_top25', 0) for v in FI_STATE['molecules'].values())
        FI_STATE['n_top1'] = sum(1 for v in FI_STATE['molecules'].values() if v.get('injected_top1'))
        FI_STATE['elapsed_s'] = round(time.time() - FI_T0, 1)
    except Exception as exc:
        FI_STATE['errors'].append(dict(where='note', molecule=str(mid), error=repr(exc)[:300]))
        return
    total = len(mols) if 'mols' in globals() else None
    if total is None or len(FI_STATE['molecules']) >= total:
        _fi_dump()


FI_NOTE = _fi_note          # always defined, so f39's hunk B is valid even when FI is off or failed to install


def _fi_dump():
    out = dict(FI_STATE)
    out['n_with_mates'] = sum(1 for v in FI_MATES.values() if v)
    try:
        with open('fi_audit.json', 'w') as fh:
            json.dump(out, fh, indent=2, default=str)
    except Exception:
        traceback.print_exc()


# ------------------------------------------------------------------ install
try:
    if not FI_ON:
        FI_STATE['status'] = 'off'
        print('FI off: candidate list untouched', flush=True)
        _fi_dump()
    elif 'V' not in globals() or not hasattr(V, 'E'):
        FI_STATE['status'] = 'error:no-engine'
        print('FI: V.E missing, candidate list untouched', flush=True)
        _fi_dump()
    else:
        _fi_fragmod()                                       # fail here, not per molecule
        _acc = _fi_formula_table()
        _uni = _fi_universe()
        _bits = V.E.pool.bits
        _drop = 0
        for _mid, (_f, _decoy, _tgt) in _acc.items():
            _rows = [(s, k) for s, k in _uni.get(_f, []) if k not in _decoy]
            _packed, _seen = [], set()
            for _s, _k in _rows:
                _d = _fi_pack(_s, _bits)
                if _d is None or _d['key'] in _seen:
                    _drop += 1
                    continue
                # the structure must still be that formula after standardisation (desalting/protonation can change it)
                # and its neutral mass must reproduce the observed precursor to 20 ppm
                if _d['formula'] != _f or abs(_d['mass'] - _tgt) > max(1e-6, _tgt * 20e-6):
                    _drop += 1
                    continue
                _seen.add(_d['key'])
                _packed.append(_d)
            if _packed:
                FI_MATES[float(_tgt)] = _packed
                FI_MATES_R[round(float(_tgt), 3)] = _packed
        FI_STATE['n_pack_dropped'] = int(_drop)
        FI_STATE['n_mates'] = sum(len(v) for v in FI_MATES.values())
        FI_STATE['status'] = 'dry' if FI_DRY else 'installed'
        if FI_DRY:
            print(f'FI dry run: {len(FI_MATES)} molecules, {FI_STATE["n_mates"]} same-formula structures '
                  f'(candidate lists untouched)', flush=True)
        else:
            V.E.candidates = _fi_wrap(V.E.candidates)
            print(f'FI installed: {len(FI_MATES)} molecules, {FI_STATE["n_mates"]} same-formula structures, '
                  f'FI_N={FI_N}', flush=True)
        _fi_dump()
except Exception:
    FI_STATE['status'] = 'error'
    FI_STATE['errors'].append(dict(where='install', error=traceback.format_exc()[-600:]))
    traceback.print_exc()
    print('FI FAILED CLOSED: engine candidate lists are exactly the incumbent ones', flush=True)
    _fi_dump()
