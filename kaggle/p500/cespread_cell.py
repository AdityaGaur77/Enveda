# ===== ours: CESPREAD - per-spectrum disagreement veto at rank 1 (LAST cell, after every other stage) =====
# Idea: a molecule has several query spectra (collision energies / adducts). Every stage upstream scores a candidate by
# AVERAGING over them, so a rank-1 candidate that wins the average but LOSES to rank 2 on every individual spectrum is
# never seen. This cell computes one untrained MetFrag-lite score per spectrum for ranks 1 and 2 and swaps them only
# when rank 2 wins every usable spectrum by a real margin.
#
# Offline evidence (analysis/deepseek/cespread_notes.md, 18 truth-labelled rank_rows.parquet runs = 693 molecules x 3
# pipeline versions, real spectra from data/train.parquet, 3 or 6 spectra per molecule):
#   baseline rank-1 accuracy 0.527, rank-2 0.290, truth in ranks 1-2 0.817, same-formula 1-2 pairs 0.946
#   literal "rank 2 wins a majority of spectra", no margin:      dMRR +0.003 at K=6 / -0.001 at K=3, CI straddles 0
#   THIS rule "rank 2 wins EVERY spectrum, mean gap > 0.02":     dMRR +0.0095 at K=6 / +0.0110 at K=3
#       K=6  fires 72/1953 (3.7%), rank 1 is right in 17% of fires, rank 2 in 68%
#       K=3  fires 110/1953 (5.6%), rank 1 is right in 20% of fires, rank 2 in 59%
#       cluster-bootstrap 90% CI on the per-molecule contribution: K=6 [+0.0049, +0.0136], K=3 [+0.0054, +0.0164]
#       held-out by shard (rule chosen on shards 0-2):  K=6 +0.0116 -> +0.0071 [+0.0011, +0.0125] on shards 3-5+fair
#                                                        K=3 +0.0150 -> +0.0065 [-0.0011, +0.0136]
#   The gain is NOT from the mean score alone: "mean gap > 0.05" with no per-spectrum structure gives +0.005,
#   CI straddling 0. Counter-evidence: HANDOFF 169, the Parallax MetFrag-lite overlay on the 0.470 base scored -0.003
#   (inside noise), so a board test is still the only proof. Cost: ~3 scored spectra x 2 candidates x 400 molecules.
#
# Fails closed: any exception keeps submission.csv bytes, writes cespread_dry.csv + cespread_audit.json, never raises
# (a commit run must submit the pipeline's own answer). A commit run is DRY: it writes cespread_dry.csv and leaves
# submission.csv alone; only the scoring rerun applies. Set _CSP_COMMIT_DRY for a rerun that is dry as well.
import os, sys, json, time, glob, uuid, io, csv, importlib.util
import numpy as np, pandas as pd

_CSP_ON = True
_CSP_MIN_SPEC = 3         # usable spectra needed (2 spectra give a coin-flip vote; measured n=2 fires 0/41)
_CSP_GAP = 0.02           # mean per-spectrum explained-intensity gap s(rank 2) - s(rank 1)
_CSP_MIN_WIN = 1.0        # share of spectra that must favour rank 2 (1.0 = every one)
_CSP_MAX_SPEC = 8         # per molecule, the tallest-peak spectra (test molecules carry 1-5)
_CSP_TOP = 25
_CSP_CAP_S = 600.0
_CSP_COMMIT_DRY = False

_CSP_SRC = r'''
"""Untrained MetFrag-lite re-scorer: how much MS/MS intensity a candidate's <=2-bond-cleavage fragments explain.

Independent of pv.py (same idea as pv.fragment_masses / explain_score_adduct, new code): enumerate the neutral masses
of the connected pieces left after removing 1 or 2 bonds of the heavy-atom graph (implicit H stay on their atom),
remember the fewest cleavages that give each mass, then match every peak against
`neutral fragment + dh*H + charge carrier` for dh in `h_shifts` and the carriers the precursor adduct allows.
A peak's credit is the weight of its cheapest explanation (1 for 0/1 cleavages, `w2` for 2, `w3` for 3),
and a spectrum's score is the credited share of its (weighted) intensity. Defaults follow the forum ablation on a
241-structure same-formula isomer panel (+0.065 MRR over the common baseline): w2=0.6, linear intensity,
tol 0.005 Da, H shifts -2..+3, at most 2 cleavages. `BASELINE_CFG` is the common/pv.py-style setting.

    score_molecule(spectra, cand_smiles, cfg=None, cache=None) -> list[float | None]

`spectra`: list of dicts {mz: ndarray, it: ndarray (base peak = 1), adduct: str, prec: float, mode: +1/-1}.
Returns one score per candidate (mean over the spectra that have peaks; higher = better), None if the SMILES does
not parse. Fragment masses are cached per SMILES in `cache` (a dict; pass one in to reuse it across molecules).
The enumeration is numba-compiled when numba is importable (pure-Python fallback otherwise, ~100x slower).
"""
from __future__ import annotations

import numpy as np

# monoisotopic masses (same values as pv.AMU); other elements come from RDKit's periodic table
AMU = {'C': 12.0, 'H': 1.00782503207, 'N': 14.0030740048, 'O': 15.9949146196, 'P': 30.97376163,
       'S': 31.97207100, 'F': 18.99840322, 'Cl': 34.96885268, 'Br': 78.9183371, 'I': 126.904473,
       'Na': 22.9897692809, 'K': 38.96370668, 'Si': 27.9769265325, 'B': 11.0093054, 'Se': 79.9165213}
H = AMU['H']
E = 0.00054857990
PROTON = H - E
H2O = 2 * H + AMU['O']
NH4 = AMU['N'] + 4 * H
FORMATE = AMU['C'] + 2 * H + 2 * AMU['O']

# charge carriers a fragment ion may keep, per precursor adduct (added to the neutral fragment mass)
CARRIERS = {
    '[M+H]+': (PROTON,), '[M-H2O+H]+': (PROTON,), '[M-2H2O+H]+': (PROTON,),
    '[M+NH4]+': (PROTON, NH4 - E), '[M+Na]+': (PROTON, AMU['Na'] - E), '[M+K]+': (PROTON, AMU['K'] - E),
    '[M-H]-': (-PROTON,), '[M-H2O-H]-': (-PROTON,), '[M+CH2O2-H]-': (-PROTON, FORMATE - PROTON),
    '[M+Cl]-': (-PROTON, AMU['Cl'] + E),
}

DEFAULT_CFG = dict(
    w1=1.0,                      # credit for a peak explained by the precursor or a 1-bond cleavage
    w2=0.6,                      # credit for a peak only explained by a 2-bond cleavage
    w3=0.3,                      # credit for 3-bond cleavages (only used when max_breaks=3)
    intensity='linear',          # 'linear' | 'sqrt' | a float power applied to `it`
    mz_power=0.0,                # extra peak weight (mz / prec) ** mz_power (0 = off)
    tol=0.005,                   # absolute m/z tolerance, Da
    h_shifts=tuple(range(-2, 4)),  # hydrogen shifts dh applied to neutral fragments (-2..+3)
    max_breaks=2,                # bond cleavages per fragment (1..3)
    max_bonds_2=100,             # above this many bonds only 1-bond cleavages are enumerated (cost cap)
    max_bonds_3=40,              # above this many bonds 3-bond cleavages are skipped
)
# the common baseline (pv.py-style): all cleavages equal, sqrt intensity, 0.01 Da, H shifts -2..+2
BASELINE_CFG = dict(DEFAULT_CFG, w2=1.0, intensity='sqrt', tol=0.01, h_shifts=tuple(range(-2, 3)))


def resolve_cfg(cfg=None):
    """DEFAULT_CFG updated with `cfg` (unknown keys raise, so typos in variants do not pass silently)."""
    out = dict(DEFAULT_CFG)
    for k, v in (cfg or {}).items():
        if k not in out:
            raise KeyError(f'frag_rescore: unknown cfg key {k!r}')
        out[k] = v
    out['h_shifts'] = tuple(int(d) for d in out['h_shifts'])
    if not 1 <= int(out['max_breaks']) <= 3:
        raise ValueError('frag_rescore: max_breaks must be 1, 2 or 3')
    return out


# ---------------------------------------------------------------------------------------------------------------
# fragment enumeration (numba kernel with a pure-Python fallback: same source)
# ---------------------------------------------------------------------------------------------------------------
def _find(parent, a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


def _emit_components(n, w, ea, eb, removed, parent, acc, out_m, out_k, cnt, k):
    """Union the kept bonds; if the graph splits, append each piece's mass with cleavage count k."""
    for a in range(n):
        parent[a] = a
        acc[a] = 0.0
    ncomp = n
    for e in range(ea.shape[0]):
        if removed[e]:
            continue
        ra = _find(parent, ea[e])
        rb = _find(parent, eb[e])
        if ra != rb:
            parent[ra] = rb
            ncomp -= 1
    if ncomp < 2:
        return cnt
    for a in range(n):
        r = _find(parent, a)
        acc[r] += w[a]
    for a in range(n):
        if parent[a] == a:
            out_m[cnt] = acc[a]
            out_k[cnt] = k
            cnt += 1
    return cnt


def _enumerate(n, w, ea, eb, max_breaks, base_components):
    """All piece masses after removing 1..max_breaks bonds (k = number removed); row 0.. are the intact pieces."""
    nb = ea.shape[0]
    n2 = nb * (nb - 1) // 2 if max_breaks >= 2 else 0
    n3 = nb * (nb - 1) * (nb - 2) // 6 if max_breaks >= 3 else 0
    cap = base_components + (base_components + 1) * nb + (base_components + 2) * n2 + (base_components + 3) * n3
    out_m = np.empty(cap, np.float64)
    out_k = np.empty(cap, np.int8)
    parent = np.empty(n, np.int64)
    acc = np.empty(n, np.float64)
    removed = np.zeros(nb, np.bool_)
    cnt = 0
    for i in range(nb):
        removed[i] = True
        cnt = _emit_components(n, w, ea, eb, removed, parent, acc, out_m, out_k, cnt, 1)
        if max_breaks >= 2:
            for j in range(i + 1, nb):
                removed[j] = True
                cnt = _emit_components(n, w, ea, eb, removed, parent, acc, out_m, out_k, cnt, 2)
                if max_breaks >= 3:
                    for l in range(j + 1, nb):
                        removed[l] = True
                        cnt = _emit_components(n, w, ea, eb, removed, parent, acc, out_m, out_k, cnt, 3)
                        removed[l] = False
                removed[j] = False
        removed[i] = False
    return out_m[:cnt], out_k[:cnt]


try:  # numba is on the Kaggle image and in requirements.txt; NUMBA_CACHE_DIR is set by nb/01_setup.py
    from numba import njit
    _find = njit(cache=True, nogil=True)(_find)
    _emit_components = njit(cache=True, nogil=True)(_emit_components)
    _enumerate = njit(cache=True, nogil=True)(_enumerate)
    HAVE_NUMBA = True
except Exception:  # pragma: no cover - fallback path
    HAVE_NUMBA = False


def mol_graph(smi):
    """(atom masses incl. implicit H, bond begin idx, bond end idx, n connected pieces) or None if unparsable."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    try:
        m = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi else None
    except Exception:
        m = None
    if m is None or m.GetNumAtoms() == 0:
        return None
    pt = Chem.GetPeriodicTable()
    w = np.empty(m.GetNumAtoms(), np.float64)
    for a in m.GetAtoms():
        s = a.GetSymbol()
        am = AMU.get(s)
        if am is None:
            am = pt.GetMostCommonIsotopeMass(s)
        w[a.GetIdx()] = am + a.GetTotalNumHs() * H
    ea = np.array([b.GetBeginAtomIdx() for b in m.GetBonds()], np.int64)
    eb = np.array([b.GetEndAtomIdx() for b in m.GetBonds()], np.int64)
    return w, ea, eb, len(Chem.GetMolFrags(m))


def fragment_levels(smi, max_breaks=2, max_bonds_2=100, max_bonds_3=40):
    """Sorted neutral fragment masses grouped by the fewest cleavages that produce them: [k=0, k=1, ..., k=max].

    k=0 holds the intact molecule (sum of its pieces, and each piece if the SMILES has several). None if the
    SMILES does not parse.
    """
    g = mol_graph(smi)
    if g is None:
        return None
    w, ea, eb, npieces = g
    nb = len(ea)
    mb = int(max_breaks)
    if mb >= 3 and nb > max_bonds_3:
        mb = 2
    if mb >= 2 and nb > max_bonds_2:
        mb = 1
    levels = [np.array([w.sum()])]
    if npieces > 1:  # salts / mixtures: each intact piece also counts as uncleaved
        from rdkit import Chem
        m = Chem.MolFromSmiles(smi)
        levels = [np.unique(np.concatenate([[w.sum()], [w[list(ix)].sum() for ix in Chem.GetMolFrags(m)]]))]
    if nb == 0:
        return levels + [np.zeros(0) for _ in range(int(max_breaks))]
    fm, fk = _enumerate(len(w), w, ea, eb, mb, npieces)
    fm = np.concatenate([levels[0], fm])
    fk = np.concatenate([np.zeros(len(levels[0]), np.int8), fk])
    key = np.round(fm, 5)
    order = np.lexsort((fk, key))                  # by mass, then fewest cleavages first
    key, fm, fk = key[order], fm[order], fk[order]
    first = np.ones(len(key), bool)
    first[1:] = key[1:] != key[:-1]
    fm, fk = fm[first], fk[first]
    return [np.sort(fm[fk == k]) for k in range(int(max_breaks) + 1)]


# ---------------------------------------------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------------------------------------------
def _carriers(adduct, mode):
    c = CARRIERS.get(adduct)
    if c is not None:
        return c
    if isinstance(adduct, str) and adduct.endswith('-'):
        return (-PROTON,)
    if isinstance(adduct, str) and adduct.endswith('+'):
        return (PROTON,)
    return (PROTON,) if (mode or 1) > 0 else (-PROTON,)


def _prep_spectrum(s, c):
    """Peak weights and the neutral masses each peak would correspond to, for every (carrier, dh) pair."""
    mz = np.asarray(s.get('mz', ()), np.float64).ravel()
    it = np.asarray(s.get('it', ()), np.float64).ravel()
    n = min(len(mz), len(it))
    mz, it = mz[:n], it[:n]
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
    mz, it = mz[ok], it[ok]
    if len(mz) == 0:
        return None
    p = c['intensity']
    iw = it if p == 'linear' else np.sqrt(it) if p == 'sqrt' else it ** float(p)
    if c['mz_power']:
        prec = float(s.get('prec') or mz.max())
        iw = iw * (mz / prec) ** float(c['mz_power'])
    tot = iw.sum()
    if not tot > 0:
        return None
    shifts = np.array([car + dh * H for car in _carriers(s.get('adduct'), s.get('mode')) for dh in c['h_shifts']])
    q = (mz[None, :] - shifts[:, None]).ravel()  # neutral mass needed, per (shift, peak)
    return iw / tot, q, len(shifts), len(mz)


def _score_spectrum(levels, weights, prep, tol):
    iw, q, ns, npk = prep
    best = np.zeros(npk)
    for arr, wt in zip(levels, weights):
        if len(arr) == 0 or wt <= 0:
            continue
        a = np.searchsorted(arr, q - tol, 'left')
        b = np.searchsorted(arr, q + tol, 'right')
        hit = (b > a).reshape(ns, npk).any(axis=0)
        best = np.where(hit & (wt > best), wt, best)
    return float(iw @ best)


def candidate_levels(smi, cfg=None, cache=None):
    """Cached fragment_levels for one SMILES under `cfg` (only the enumeration keys matter)."""
    return _levels_cached(smi, resolve_cfg(cfg), cache)


def _levels_cached(smi, c, cache):
    key = (smi, int(c['max_breaks']), int(c['max_bonds_2']), int(c['max_bonds_3']))
    if cache is not None and key in cache:
        return cache[key]
    try:
        lv = fragment_levels(smi, c['max_breaks'], c['max_bonds_2'], c['max_bonds_3'])
    except Exception:
        lv = None
    if cache is not None:
        cache[key] = lv
    return lv


def score_molecule(spectra, cand_smiles, cfg=None, cache=None):
    """One score per candidate: mean explained-intensity share over the molecule's spectra (None: unparsable)."""
    c = resolve_cfg(cfg)
    cache = {} if cache is None else cache
    weights = [1.0, float(c['w1']), float(c['w2']), float(c['w3'])][: int(c['max_breaks']) + 1]
    preps = [p for p in (_prep_spectrum(s, c) for s in (spectra or [])) if p is not None]
    tol = float(c['tol'])
    out = []
    for smi in cand_smiles:
        lv = _levels_cached(smi, c, cache)
        if lv is None:
            out.append(None)
            continue
        if not preps:
            out.append(0.0)
            continue
        out.append(float(np.mean([_score_spectrum(lv, weights, p, tol) for p in preps])))
    return out


def warmup():
    """Compile the numba kernel once (a few seconds) so the first real molecule is not charged for it."""
    fragment_levels('CCOC(=O)c1ccccc1O')
    return HAVE_NUMBA
'''


def _csp_parse(raw):
    rd = csv.reader(io.StringIO(raw.decode('utf-8')))
    assert next(rd) == ['molecule_id', 'smiles'], 'unexpected submission header'
    out = {}
    for r in rd:
        if not r:
            continue
        assert len(r) == 2, r[:3]
        assert r[0] not in out, 'duplicate molecule_id ' + r[0]
        out[r[0]] = r[1].split(';')
    return out


def _csp_ok(L):
    return 1 <= len(L) <= _CSP_TOP and len(set(L)) == len(L) and all(isinstance(t, str) and t and ';' not in t for t in L)


def _csp_render(before, rows, out):
    """Rewrite only the molecules whose list changed; byte-identical elsewhere."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator='\n')
    w.writerow(['molecule_id', 'smiles'])
    for m in rows:
        w.writerow([m, ';'.join(out[m])])
    return buf.getvalue().encode('utf-8')


def _csp_frag(root):
    """Write the embedded frag_rescore module into ROOT once and import it (numba if present, else pure numpy)."""
    path = os.path.join(root, 'cespread_frag_rescore.py')
    try:
        if not os.path.isfile(path) or open(path, encoding='utf-8').read() != _CSP_SRC:
            open(path, 'w', encoding='utf-8', newline='\n').write(_CSP_SRC)
    except Exception:
        pass
    if root not in sys.path:
        sys.path.insert(0, root)
    spec = importlib.util.spec_from_file_location('cespread_frag_rescore', path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules['cespread_frag_rescore'] = mod
    spec.loader.exec_module(mod)
    try:
        mod.warmup()
    except Exception:
        pass
    return mod


def _csp_spectra(root, inp, ids, audit):
    """{molecule: [spectrum dicts]} for the 400 visible molecules: the pipeline's own query file first, test.parquet next."""
    frame = None
    own = os.path.join(root, 'effective_query_spectra.parquet')
    if os.path.isfile(own):
        try:
            frame = pd.read_parquet(own)
            audit['spectra_source'] = 'effective_query_spectra.parquet'
        except Exception:
            frame = None
    if frame is None or 'molecule_id' not in frame.columns or not len(frame):
        hits = sorted(glob.glob(os.path.join(inp, '**', 'test.parquet'), recursive=True), key=len)
        assert hits, 'test.parquet not found'
        frame = pd.read_parquet(hits[0])
        audit['spectra_source'] = os.path.relpath(hits[0], inp)
    frame = frame[frame['molecule_id'].astype(str).isin(ids)]
    audit['spectra_rows'] = int(len(frame))
    out = {}
    for r in frame.itertuples(index=False):
        try:
            mz = np.asarray(r.ms2_mzs, np.float64).ravel()
            it = np.asarray(r.ms2_normalized_intensities, np.float64).ravel()
            n = min(len(mz), len(it))
            mz, it = mz[:n], it[:n]
            ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
            mz, it = mz[ok], it[ok]
            prec = float(r.precursor_mz)
            if len(mz) < 3 or not prec > 0:
                continue
            ad = str(r.adduct)
            mode = 1 if str(getattr(r, 'ionization_mode', 'positive')).lower().startswith('pos') else -1
            out.setdefault(str(r.molecule_id), []).append(
                dict(mz=mz, it=it, prec=prec, adduct=ad, mode=mode, npk=len(mz)))
        except Exception:
            continue
    for m in list(out):                      # tallest-peak spectra only: same peaks the scorer sees, bounded cost
        out[m] = sorted(out[m], key=lambda s: -s['npk'])[:_CSP_MAX_SPEC]
    return out


def _csp_vote(scores):
    """Per-spectrum [s(rank 1), s(rank 2)] pairs -> (share of spectra won by rank 2, mean gap)."""
    d = np.asarray(scores, np.float64)
    if d.ndim != 2 or d.shape[1] != 2 or not len(d) or not np.isfinite(d).all():
        return None
    a = d[:, 0]
    b = d[:, 1]
    return float((b > a).mean()), float(np.mean(b - a))


def _csp_fires(share, gap, n_spec):
    return (n_spec >= _CSP_MIN_SPEC and share is not None and share >= _CSP_MIN_WIN and gap > _CSP_GAP)


def cespread_run(work='/kaggle/working', inp='/kaggle/input', is_rerun=True, cap_s=_CSP_CAP_S):
    t0 = time.time()
    before = b''
    audit = dict(status='started', rerun=bool(is_rerun), molecules=0, with_rank2=0, scored=0, fires=0,
                 moved=[], skipped={}, rule=dict(min_spec=_CSP_MIN_SPEC, win_share=_CSP_MIN_WIN, gap=_CSP_GAP),
                 timings=dict())
    sub_path = os.path.join(work, 'submission.csv')
    per = {}
    try:
        before = open(sub_path, 'rb').read()
        lists = _csp_parse(before)
        rows = list(lists)
        audit['molecules'] = len(lists)
        assert all(_csp_ok(L) for L in lists.values()), 'incumbent submission is not 1..25 legal'
        t = time.time()
        spec = _csp_spectra(work, inp, set(rows), audit)
        audit['timings']['spectra_s'] = round(time.time() - t, 1)
        audit['molecules_with_spectra'] = int(len(spec))
        t = time.time()
        frag = _csp_frag(work)
        audit['timings']['import_s'] = round(time.time() - t, 1)
        cache = {}
        out = {m: list(L) for m, L in lists.items()}
        changed = 0
        for mid in rows:
            L = lists[mid]
            if len(L) < 2:
                per[mid] = dict(status='no_rank2')
                continue
            audit['with_rank2'] += 1
            sp = spec.get(mid)
            if not sp or len(sp) < _CSP_MIN_SPEC:
                per[mid] = dict(status='too_few_spectra', n=0 if not sp else len(sp))
                audit['skipped']['too_few_spectra'] = audit['skipped'].get('too_few_spectra', 0) + 1
                continue
            if time.time() > t0 + float(cap_s):
                per[mid] = dict(status='timed_out')
                audit['skipped']['timed_out'] = audit['skipped'].get('timed_out', 0) + 1
                continue
            scores = []
            bad = False
            for s in sp:
                try:
                    v = frag.score_molecule([s], [L[0], L[1]], cache=cache)
                except Exception:
                    bad = True
                    break
                if (v is None or len(v) != 2 or v[0] is None or v[1] is None
                        or not np.isfinite(v[0]) or not np.isfinite(v[1])):
                    bad = True
                    break
                scores.append(v)
            if bad:
                per[mid] = dict(status='unscorable', n=len(sp))
                audit['skipped']['unscorable'] = audit['skipped'].get('unscorable', 0) + 1
                continue
            vote = _csp_vote(scores)
            if vote is None:
                per[mid] = dict(status='unscorable')
                continue
            share, gap = vote
            audit['scored'] += 1
            rec = dict(n_spectra=len(sp), win_share=round(share, 3), gap=round(gap, 4),
                       gap_min=round(float(np.min([b - a for a, b in scores])), 4))
            if _csp_fires(share, gap, len(sp)):
                new = [L[1], L[0]] + L[2:]
                assert _csp_ok(new), 'illegal swapped list'
                out[mid] = new
                changed += 1
                audit['fires'] += 1
                audit['moved'].append(dict(molecule_id=mid, **rec))
                rec['status'] = 'swapped'
            else:
                rec['status'] = 'kept'
            per[mid] = rec
        audit['changed'] = changed
        after = _csp_render(before, rows, out)
        new_lists = _csp_parse(after)
        assert list(new_lists) == rows, 'molecule order changed'
        moved_ids = {x['molecule_id'] for x in audit['moved']}
        for m in rows:
            if m not in moved_ids:
                assert new_lists[m] == lists[m], 'untouched molecule changed: ' + m
        audit['timings']['total_s'] = round(time.time() - t0, 1)
        open(os.path.join(work, 'cespread_dry.csv'), 'wb').write(after)
        _apply = bool(is_rerun) and not _CSP_COMMIT_DRY
        if _apply:
            if changed:
                assert open(sub_path, 'rb').read() == before, 'submission changed concurrently'
                open(os.path.join(work, 'submission_pre_cespread.csv'), 'wb').write(before)
                tmp = sub_path + '.cespread_' + uuid.uuid4().hex
                with open(tmp, 'wb') as h:
                    h.write(after)
                    h.flush()
                    os.fsync(h.fileno())
                os.replace(tmp, sub_path)
            audit['status'] = 'applied' if changed else 'applied (no list changed)'
        else:
            audit['status'] = ('commit dry run: submission.csv untouched, cespread_dry.csv written'
                               if not is_rerun else 'dry run (_CSP_COMMIT_DRY): cespread_dry.csv written')
    except Exception as e:
        audit.update(status='failed closed: submission kept', exception=repr(e)[:500],
                     timings=dict(audit.get('timings', {}), total_s=round(time.time() - t0, 1)))
        try:
            if before:
                open(os.path.join(work, 'cespread_dry.csv'), 'wb').write(before)
        except Exception:
            pass
    audit['per_molecule'] = per
    try:
        json.dump(audit, open(os.path.join(work, 'cespread_audit.json'), 'w'), indent=1, default=str)
    except Exception:
        pass
    print('[cespread]', {k: v for k, v in audit.items() if k not in ('per_molecule', 'moved')}, flush=True)
    if audit.get('moved'):
        print('[cespread] moved', json.dumps(audit['moved'][:12]), flush=True)
    return audit


# self-checks: the vote, the rule boundary, and the list helpers
_v = _csp_vote([[0.10, 0.20], [0.12, 0.30], [0.00, 0.05]])
assert _v[0] == 1.0 and abs(_v[1] - 0.11) < 1e-12, _v
_v = _csp_vote([[0.10, 0.20], [0.30, 0.12]])
assert _v[0] == 0.5 and abs(_v[1] + 0.04) < 1e-12, _v
assert _csp_fires(1.0, 0.021, 3) and not _csp_fires(1.0, 0.019, 3)
assert not _csp_fires(1.0, 0.5, 2)                       # two spectra are a coin flip: measured 0/41 fires
assert not _csp_fires(0.99, 0.5, 6)                      # one losing spectrum is enough to abstain
assert _csp_ok(['CCO', 'c1ccccc1']) and not _csp_ok([]) and not _csp_ok(['CCO', 'CCO'])
assert _csp_vote([[0.1, float('nan')], [0.1, 0.2], [0.1, 0.3]]) is None

_CSP_NOTEBOOK = __name__ == '__main__'   # notebook cell; exec()/import in a local test passes another __name__
if _CSP_NOTEBOOK and _CSP_ON:
    _csp_rerun = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    _csp_root = str(globals().get('ROOT', '/kaggle/working'))
    _csp_left = 8.7 * 3600 - (time.time() - float(globals().get('NB_T0', time.time())))
    try:
        if _csp_rerun and not bool(globals().get('PIPELINE_DONE')):
            _csp_audit = dict(status='pipeline not done: original bytes kept', is_rerun=True)
        elif _csp_left < 90:
            _csp_audit = dict(status='session time guard: original bytes kept', left_s=round(_csp_left),
                              is_rerun=_csp_rerun)
        else:
            _csp_audit = cespread_run(work=_csp_root, inp=str(globals().get('INPUT', '/kaggle/input')),
                                      is_rerun=_csp_rerun, cap_s=min(_CSP_CAP_S, max(60.0, _csp_left - 100)))
            _csp_audit['left_s'] = round(_csp_left)
    except Exception as _csp_e:
        _csp_audit = dict(status='failed closed: original bytes kept', exception=repr(_csp_e)[:500],
                          is_rerun=_csp_rerun)
        try:
            json.dump(_csp_audit, open(os.path.join(_csp_root, 'cespread_audit.json'), 'w'), indent=1, default=str)
        except Exception:
            pass
    _csp_audit['is_rerun'] = bool(_csp_rerun)
    print('[cespread]', json.dumps({k: v for k, v in _csp_audit.items()
                                    if k not in ('per_molecule', 'moved')}, default=str), flush=True)
