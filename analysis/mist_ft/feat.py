"""MIST input featurizer (pure numpy, runs locally and on Kaggle): neutral sub-formula of the precursor formula for each
peak (closest within ppm), top-MAXP assigned peaks by intensity, plus a final CLS row holding the full formula.
Same scheme as analysis/frigid/run_frigid.py (assign_subformulae + mist_feature), vectorised, with a formula grid cache.
Element order / masses / ion list = mist.utils.chem_utils (FRIGID repo, MIT/Apache); prep.py asserts the masses.
featurize() -> (form uint8 [n+1, 18], inten float32 [n+1], ion_idx int) or None when no peak is assigned."""
import re
from functools import lru_cache
import numpy as np

EL = ['C', 'H', 'As', 'B', 'Br', 'Cl', 'Co', 'F', 'Fe', 'I', 'K', 'N', 'Na', 'O', 'P', 'S', 'Se', 'Si']
MASS = np.array([12.0, 1.007825032, 74.9215965, 11.0093054, 78.9183371, 34.96885268, 58.933195, 18.99840322,
                 55.9349375, 126.904473, 38.96370668, 14.003074, 22.98976928, 15.99491462, 30.97376163, 31.972071,
                 79.9165213, 27.97692653])
E = 0.00054858
M_ = dict(zip(EL, MASS))
ION_LST = ['[M+H]+', '[M+Na]+', '[M+K]+', '[M-H2O+H]+', '[M+H3N+H]+', '[M]+', '[M-H4O2+H]+']
ADDUCT = {'[M+H]+': '[M+H]+', '[M+Na]+': '[M+Na]+', '[M+K]+': '[M+K]+', '[M-H2O+H]+': '[M-H2O+H]+',
          '[M+NH4]+': '[M+H3N+H]+', '[M]+': '[M]+', '[M-2H2O+H]+': '[M-H4O2+H]+'}
SHIFT = {'[M+H]+': M_['H'] - E, '[M+Na]+': M_['Na'] - E, '[M+K]+': M_['K'] - E,
         '[M-H2O+H]+': -M_['O'] - M_['H'] - E, '[M+H3N+H]+': M_['N'] + 4 * M_['H'] - E, '[M]+': -E,
         '[M-H4O2+H]+': -2 * M_['O'] - 3 * M_['H'] - E}
FRE = re.compile(r'([A-Z][a-z]?)(\d*)')
MAX_GRID = 400_000  # shortcut: formulas with a bigger sub-formula grid are skipped (very large molecules), raise if needed


def dense(formula):
    """Formula string -> int vector over EL, or None (unknown element / unparsable). Charge signs are ignored."""
    f = re.sub(r'[+-]\d*$', '', formula.strip())
    v = np.zeros(len(EL), np.int64)
    pos = 0
    for m in FRE.finditer(f):
        if m.start() != pos or m.group(1) not in M_:
            return None
        v[EL.index(m.group(1))] += int(m.group(2) or 1)
        pos = m.end()
    return v if pos == len(f) and v.sum() else None


@lru_cache(maxsize=8192)
def _grid(formula):
    full = dense(formula)
    if full is None or full.max() > 255:
        return None
    nh = [i for i in np.nonzero(full)[0] if EL[i] != 'H']
    size = int(np.prod([full[i] + 1 for i in nh])) if nh else 1
    if size > MAX_GRID:
        return None
    g = np.array(np.meshgrid(*[np.arange(full[i] + 1) for i in nh], indexing='ij')).reshape(len(nh), -1).T if nh \
        else np.zeros((1, 0), np.int64)
    return full, nh, g.astype(np.int16), g @ MASS[nh] if nh else np.zeros(1)


def featurize(formula, adduct, mz, it, ppm=20.0, maxp=20, prefilter=60):
    ion = ADDUCT.get(adduct)
    gr = _grid(formula) if ion else None
    if gr is None:
        return None
    full, nh, g, gmass = gr
    mz = np.asarray(mz, float); it = np.asarray(it, float)
    o = np.argsort(-it)[:prefilter]
    mz, it = mz[o], it[o]
    hmax, mh = full[EL.index('H')], MASS[1]
    rows, ws, seen = [], [], set()
    for m, w in zip(mz, it):
        t = m - SHIFT[ion]
        h = np.rint((t - gmass) / mh)
        err = np.abs(gmass + h * mh - t) / max(m, 1.0) * 1e6
        err[(h < 0) | (h > hmax)] = np.inf
        j = int(np.argmin(err))
        if err[j] > ppm or w <= 0:
            continue
        v = np.zeros(len(EL), np.int64); v[nh] = g[j]; v[1] = int(h[j])
        k = v.tobytes()
        if k in seen:  # peaks already sorted by intensity: keep the strongest peak per sub-formula
            continue
        seen.add(k); rows.append(v); ws.append(w)
        if len(rows) == maxp:
            break
    if not rows:
        return None
    ws = np.array(ws) / max(ws)
    form = np.vstack(rows + [full]).astype(np.uint8)
    return form, np.append(ws, 1.0).astype(np.float32), ION_LST.index(ion)


def collate(feats, aug_drop=0.0, rng=None):
    """List of (form, inten, ion) -> ScaledMIST batch dict (CLS row last; frag type 0, cls type 3)."""
    if aug_drop > 0:
        out = []
        for f, w, ion in feats:
            n = len(f) - 1
            keep = rng.random(n) >= aug_drop
            if not keep.any():
                keep[rng.integers(n)] = True
            keep = np.append(keep, True)
            fw = w[keep].copy(); fw[:-1] /= fw[:-1].max()
            out.append((f[keep], fw, ion))
        feats = out
    B, L = len(feats), max(len(f) for f, _, _ in feats)
    form = np.zeros((B, L, len(EL)), np.float32); inten = np.zeros((B, L), np.float32)
    types = np.zeros((B, L), np.int64); ionv = np.zeros((B, L), np.float32); npk = np.zeros(B, np.int64)
    for b, (f, w, ion) in enumerate(feats):
        n = len(f)
        form[b, :n] = f; inten[b, :n] = w; types[b, n - 1] = 3; ionv[b, :n] = ion; npk[b] = n
    import torch
    return dict(types=torch.from_numpy(types), form_vec=torch.from_numpy(form), ion_vec=torch.from_numpy(ionv),
                intens=torch.from_numpy(inten), num_peaks=torch.from_numpy(npk), instruments=torch.zeros(B))


if __name__ == '__main__':  # self-check: glucose [M+Na]+ fragment and the CLS row
    f = featurize('C6H12O6', '[M+Na]+', [203.0526, 185.0420, 50.0], [1.0, 0.5, 0.2])
    assert f is not None and f[0].shape == (3, 18) and f[2] == 1, f
    assert f[0][0].tolist() == dense('C6H12O6').tolist() and f[0][1].tolist() == dense('C6H10O5').tolist()
    assert dense('C10H12N+').tolist() == dense('C10H12N').tolist() and dense('C6H5Xx') is None
    b = collate([f, f], aug_drop=0.5, rng=np.random.default_rng(0))
    assert b['types'][0, b['num_peaks'][0] - 1] == 3
    print('feat ok')
