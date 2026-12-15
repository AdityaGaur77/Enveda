# ===== ours: E180LIB - the enveda-180 train library as a first-class reference library (LAST cell, after VT) =====
# The base pipeline's only library evidence (library_max) comes from the EXTERNAL library: the 1,153,785-row /
# 182,941-structure enveda-180 library is a label source there, never a reference library. This cell makes it one. On 60
# visible test molecules the best NON-self enveda-180 spectrum at the same adduct within 10 mDa of the precursor scores
# modified cosine mean 0.856 / median 0.875 / p90 0.966; the external library gets mean 0.328 / max 0.758 on the same
# queries: same instrument (timsTOF), far denser analog channel. Neither label reading is assumed - (a) the annotation
# IS the compound (audit best_is_annotation / cos_annotation), or (b) the rows were relabelled and the neighbours are
# still correctly labelled. The row that IS this query (cos ~1) and every other row of that structure are always
# excluded. Per molecule (its spectra, most peaks first, at most _EL_MAXQ): enveda-180 rows at the same adduct within
# +-_EL_DPREC of the precursor, one signature per row, one cosine per (row, query); per structure the max over rows
# (self dropped), per molecule the max over spectra. Candidates (cos >= _EL_MIN_COS, not the annotation, not listed, one
# per metric key) go after the incumbent rank-1 block in cosine order, or at rank 1 when _EL_RANK1; truncate to 25, top
# up from the incumbent tail. Fails closed and never raises; a commit run APPLIES (atomic replace) only when the
# pipeline actually ran and _EL_COMMIT_DRY is clear; e180lib_dry.csv
# always records what this run wrote.
import os, sys, json, time, glob, uuid, io, csv
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog('rdApp.*')
_EL_ON, _EL_RANK1, _EL_COMMIT_DRY = True, False, False   # RANK1: best e180lib hit at rank 1; DRY: commit dry run only
_EL_PIPE = False      # set by the cell tail from PIPELINE_DONE: a fast commit run has a placeholder, never apply to it
_EL_MIN_COS, _EL_TOPK, _EL_MAXQ = 0.90, 8, 3            # cosine gate, max inserted, spectra used per molecule
_EL_PPM = _EL_DPREC = 0.01      # Da, NOT ppm: a fixed-width precursor window, as measured
_EL_CAP_S, _EL_TOP, _EL_MAXPK = 900.0, 25, 80
_EL_SPLICE_AT = 5   # insert after rank 5: ranks 2-5 are worth 0.037 (measured), ranks 6-25 ~0.001
_EL_BIN, _EL_SELF = 0.02, 0.999                          # 0.02 Da bins; a row this close to the query is its duplicate
_EL_K, _EL_TAUT = {}, rdMolStandardize.TautomerEnumerator()
_EL_COLS = ['ingest_lib', 'inchikey14', 'normalized_smiles', 'adduct', 'precursor_mz', 'num_peaks',
            'base_peak_intensity']
_EL_TCOLS = ['molecule_id', 'adduct', 'precursor_mz', 'base_peak_intensity', 'ms2_mzs', 'ms2_normalized_intensities']


def _el_find(p, inp):
    h = sorted(glob.glob(f'{inp}/**/{p}', recursive=True), key=len); assert h, p
    return h[0]


def _el_parse(raw):
    rd = csv.reader(io.StringIO(raw.decode('utf-8'))); assert next(rd) == ['molecule_id', 'smiles'], 'bad header'
    r = [x for x in rd if x]; assert all(len(x) == 2 for x in r), r[:3]
    o = {x[0]: x[1].split(';') for x in r}; assert len(o) == len(r), 'duplicate molecule_id'
    return o


def _el_ok(L):
    return 1 <= len(L) <= _EL_TOP and len(set(L)) == len(L) and all(isinstance(t, str) and t and ';' not in t for t in L)


def _el_key(smi):
    """Metric key: first 14 InChIKey chars of the tautomer-canonical molecule (the notebook's _to_k14 / src/metric.py
    ik14 recipe). The metric compares exactly this, so insertion and dedup must too."""
    if smi not in _EL_K:
        try:
            m = Chem.MolFromSmiles(str(smi))
            _EL_K[smi] = Chem.MolToInchiKey(_EL_TAUT.Canonicalize(m))[:14] if m is not None else None
        except Exception:
            _EL_K[smi] = None
    return _EL_K[smi]


def _el_sig(mz, it, prec):
    """Modified cosine signature: sqrt intensity, 0.02 Da bins (tallest per bin), top 80, only mz <= prec + 1."""
    try:
        mz = np.asarray(mz, float).ravel(); it = np.asarray(it, float).ravel(); n = min(len(mz), len(it))
        ok = np.isfinite(mz[:n]) & (it[:n] > 0) & (mz[:n] <= float(prec) + 1.0)
        b = np.round(mz[:n][ok] / _EL_BIN).astype(np.int64); w = np.sqrt(it[:n][ok])
        if not len(b):
            return None
        u, inv = np.unique(b, return_inverse=True); v = np.full(len(u), -1.0); np.maximum.at(v, inv, w)
        k = np.argsort(-v, kind='stable')[:_EL_MAXPK]
        return u[k], v[k]
    except Exception:
        return None


def _el_cos(q, r):
    """Cosine over the shared bins (0 when fewer than 2 bins are shared)."""
    if q is None or r is None:
        return 0.0
    common, iq, ir = np.intersect1d(q[0], r[0], return_indices=True)
    den = float(np.linalg.norm(q[1]) * np.linalg.norm(r[1])) if len(common) >= 2 else 0.0
    return float(np.dot(q[1][iq], r[1][ir]) / den) if den else 0.0


def _el_flat(c):
    """A pyarrow list column as (offsets, values) numpy views, so no Python list is built per row."""
    c = c.combine_chunks() if hasattr(c, 'combine_chunks') else c
    return c.offsets.to_numpy(), c.values.to_numpy(False)


def _el_ann(te, tr):
    """{molecule: inchikey14 of its own duplicate enveda-180 row} when all matched spectra agree; the key (precursor
    4 dp, adduct, num_peaks, base peak intensity) finds that row without reading ms2."""
    f = lambda d, c: d[c].astype(float).fillna(-1.0) if c == 'base_peak_intensity' else d[c].astype(float).round(4)
    a = pd.DataFrame(dict(m=te.molecule_id, adduct=te.adduct, n=te.npk,
                          k=f(te, 'precursor_mz'), b=f(te, 'base_peak_intensity')))
    b = pd.DataFrame(dict(adduct=tr.adduct, n=tr.num_peaks, k=f(tr, 'precursor_mz'),
                          b=f(tr, 'base_peak_intensity'), s=tr.inchikey14))
    o = {}
    for mid, g in a.merge(b, on=['adduct', 'n', 'k', 'b']).groupby('m', sort=False):
        s = g.s.dropna().unique()
        if len(s) == 1 and isinstance(s[0], str) and s[0]:
            o[mid] = s[0]
    return o


def _el_scan(path, qs, deadline, A):
    """ONE streaming pass over the enveda-180 ms2 rows (never one pass per molecule): a signature for every row inside a
    query window, one cosine per (row, query) -> {molecule: {inchikey14: [cos_max, cos_max_non_self]}}."""
    import pyarrow.dataset as ds
    S = {}
    for a in {q['adduct'] for q in qs}:          # per adduct: the query precursor array, sorted once
        ii = np.array([i for i, q in enumerate(qs) if q['adduct'] == a])
        o = np.argsort([qs[i]['prec'] for i in ii], kind='stable')
        S[a] = (np.array([qs[i]['prec'] for i in ii], float)[o], ii[o])
    best, n = {}, 0
    for bt in ds.dataset(path, format='parquet').scanner(
            columns=['ingest_lib', 'precursor_mz', 'adduct', 'inchikey14', 'ms2_mzs', 'ms2_normalized_intensities'],
            filter=ds.field('ingest_lib') == 'enveda-180', batch_size=20000).to_batches():
        p = bt.column('precursor_mz').to_numpy(zero_copy_only=False).astype(float)
        a = bt.column('adduct').to_pandas().astype(str).to_numpy()
        ik = bt.column('inchikey14').to_pandas().astype(str).to_numpy()
        om, vm = _el_flat(bt.column('ms2_mzs')); oi, vi = _el_flat(bt.column('ms2_normalized_intensities'))
        for a2, (pp, ii) in S.items():
            sel = np.flatnonzero(a == a2)
            lo = np.searchsorted(pp, p[sel] - _EL_DPREC, 'left'); hi = np.searchsorted(pp, p[sel] + _EL_DPREC, 'right')
            k2 = hi > lo
            for r, l, h in zip(sel[k2].tolist(), lo[k2].tolist(), hi[k2].tolist()):
                s = _el_sig(vm[om[r]:om[r + 1]], vi[oi[r]:oi[r + 1]], p[r])
                if s is None:
                    continue
                n += 1; k = ik[r]
                for qi in ii[l:h].tolist():
                    c = _el_cos(qs[qi]['sig'], s); d = best.setdefault(qs[qi]['mid'], {}); e = d.get(k)
                    if e is None:
                        d[k] = [c, c if c < _EL_SELF else 0.0]
                    else:
                        e[0] = max(e[0], c); e[1] = max(e[1], c) if c < _EL_SELF else e[1]
        assert time.time() < deadline, 'enveda-180 reference scan over budget'
    A['ref_rows_scored'] = n; assert n, 'no enveda-180 row scored'
    return best


def _el_fuse(L, d, sm, ann_ik, rank1=None, top=None):
    """Set the annotation structure aside, keep the rows at or above the cosine gate, collapse them to structures
    (metric key, max non-self cos). Insert the survivors AFTER rank _EL_SPLICE_AT (or at rank 1 when rank1), never
    repeating a structure. -> (new list or None, number inserted, cos of the annotation or None, cos_best, key)."""
    rank1 = _EL_RANK1 if rank1 is None else rank1; top = _EL_TOP if top is None else top
    ca = d.get(ann_ik, [0.0, 0.0])[1] if ann_ik else None
    m, cb = {}, None
    for k, c in d.items():
        if k == ann_ik:
            continue
        cb = c[1] if cb is None or c[1] > cb else cb   # ungated: the audit's best non-annotation cosine
        if c[1] < _EL_MIN_COS:                         # gate first: only survivors need a metric key
            continue
        smi = sm.get(k); kk = _el_key(smi) if smi else None
        if kk is not None and (kk not in m or c[1] > m[kk][0]):
            m[kk] = [c[1], smi]
    cands = sorted(((v[0], kk, v[1]) for kk, v in m.items()), key=lambda x: -x[0])
    has = {k for k in map(_el_key, L) if k}; add = []
    for c, k, s in cands:
        if k not in has and len(add) < _EL_TOPK:
            add.append((c, k, s)); has.add(k)
    if not add:
        return None, 0, ca, cb, (cands[0][1] if cands else None)
    if rank1:                                        # the guarded rank-1 takeover (off by default)
        head, rest, from_ = [add[0][2], L[0]], add[1:], 1
    else:                                            # ranks 1..5 untouched; the dead tail absorbs the insertions
        k = min(_EL_SPLICE_AT, len(L))
        head, rest, from_ = list(L[:k]), add, k
    new = head + [s for _, _, s in rest] + list(L[from_:])
    for s in L:                                  # fewer than 25 survive: top up from the incumbent tail
        if len(new) < top and s not in new:
            new.append(s)
    return new[:top], len(add), ca, cb, cands[0][1]


def _el_render(before, rows, out, changed):
    """Rebuild the CSV, replacing ONLY the lines of `changed` molecules (every other line stays byte-for-byte)."""
    text = before.decode('utf-8'); lines = text.split('\n'); tail = text.endswith('\n')
    if tail:
        lines = lines[:-1]
    assert lines and len(lines) - 1 == len(rows), (len(lines) - 1, len(rows))
    new = [lines[0]]
    for line, mid in zip(lines[1:], rows):
        if mid in changed:
            st = io.StringIO(newline=''); csv.writer(st, lineterminator='').writerow([mid, ';'.join(out[mid])])
            new.append(st.getvalue())
        else:
            new.append(line)
    return ('\n'.join(new) + ('\n' if tail else '')).encode('utf-8')


def el_run(work='/kaggle/working', inp='/kaggle/input', is_rerun=True, cap_s=_EL_CAP_S):
    t0 = time.time(); dl = t0 + float(cap_s); before = b''
    sub, aud, dry = (os.path.join(work, x) for x in ('submission.csv', 'e180lib_audit.json', 'e180lib_dry.csv'))
    A = dict(status='started', rerun=bool(is_rerun), molecules=0, protected=0, changed=0, inserted=0,
             already_in_incumbent=0, best_is_annotation=0, nothing_new=0, no_ref_rows=0, annotation_missing=0,
             min_cos=_EL_MIN_COS, topk=_EL_TOPK, rank1=bool(_EL_RANK1), timings={})
    try:
        before = open(sub, 'rb').read(); L0 = _el_parse(before); rows = list(L0)
        A['molecules'] = len(L0); assert all(_el_ok(L) for L in L0.values()), 'incumbent submission is not 1..25 legal'
        t = time.time(); tp = _el_find('train.parquet', inp)
        tr = pd.read_parquet(tp, columns=_EL_COLS, filters=[('ingest_lib', '==', 'enveda-180')])
        tr = tr[tr.ingest_lib.astype(str) == 'enveda-180'].reset_index(drop=True); assert len(tr), 'no enveda-180 rows'
        te = pd.read_parquet(_el_find('test.parquet', inp), columns=_EL_TCOLS)
        te['molecule_id'] = te.molecule_id.astype(str); te = te[te.molecule_id.isin(set(rows))].copy()
        te['npk'] = te.ms2_mzs.map(len).astype(int)
        ann = _el_ann(te, tr); sm = dict(zip(tr.inchikey14.astype(str), tr.normalized_smiles))
        qs = []                              # one signature per spectrum, most peaks first, _EL_MAXQ per molecule
        for mid, g in te.groupby('molecule_id', sort=False):
            for r in g.sort_values('npk', ascending=False, kind='stable').head(_EL_MAXQ).itertuples():
                s = _el_sig(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz))
                if s is not None:
                    qs.append(dict(mid=str(mid), adduct=str(r.adduct), prec=float(r.precursor_mz), sig=s))
        A.update(ref_rows=int(len(tr)), ref_structures=int(tr.inchikey14.nunique()), queries=len(qs),
                 annotations=len(ann), timings=dict(read_s=round(time.time() - t, 1)))
        t = time.time(); best = _el_scan(tp, qs, dl, A); A['timings']['scan_s'] = round(time.time() - t, 1)
        t = time.time()
        out, ch, cb, nr = {m: list(L) for m, L in L0.items()}, {}, [], []
        for mid in rows:
            d = best.get(mid) or {}
            if not d:
                A['no_ref_rows'] += 1; continue
            ak = ann.get(mid); A['annotation_missing'] += ak is None
            new, n, ca, cbest, kbest = _el_fuse(L0[mid], d, sm, ak)
            nr.append(len(d)); cb.append(cbest)
            A['best_is_annotation'] += ca is not None and (cbest is None or ca > cbest)
            A['already_in_incumbent'] += kbest in {k for k in map(_el_key, L0[mid]) if k}
            if new is None:                   # nothing at or above the gate, or only structures already listed
                A['nothing_new'] += 1; continue
            assert _el_ok(new), 'illegal list for ' + mid
            A['inserted'] += n
            if new != L0[mid]:
                out[mid] = new; ch[mid] = True; A['changed'] += 1
        A['protected'] = A['molecules'] - A['changed']
        A['timings']['fuse_s'] = round(time.time() - t, 1)
        A['n_ref_rows_median'] = float(np.median(nr)) if nr else None; A['with_refs'] = len(nr)
        c = np.array([x for x in cb if x is not None], float)
        if len(c):
            A['best_cos'] = dict(zip(('p10', 'p50', 'p90'), [round(float(x), 3) for x in np.percentile(c, [10, 50, 90])]))
            A.update(best_cos_mean=round(float(c.mean()), 3), frac_best_ge_090=round(float((c >= .9).mean()), 3),
                     frac_best_ge_095=round(float((c >= .95).mean()), 3))
        assert all(_el_ok(L) for L in out.values()), 'illegal output list'
        for m in ch:
            assert _EL_RANK1 or out[m][0] == L0[m][0], 'incumbent rank 1 moved: ' + m
        after = _el_render(before, rows, out, ch); nl = _el_parse(after)
        assert list(nl) == rows, 'molecule order changed'
        for m in rows:
            assert (nl[m] == L0[m]) if m not in ch else (len(nl[m]) == len(set(nl[m]))), 'bad line: ' + m
        A['timings']['total_s'] = round(time.time() - t0, 1)
        open(dry, 'wb').write(after)                       # always: what this run would submit
        if is_rerun or (bool(_EL_PIPE) and not _EL_COMMIT_DRY):
            if ch:
                assert open(sub, 'rb').read() == before, 'submission changed concurrently'
                open(os.path.join(work, 'submission_pre_e180lib.csv'), 'wb').write(before)
                tmp = sub + '.e180lib_' + uuid.uuid4().hex
                with open(tmp, 'wb') as h:
                    h.write(after); h.flush(); os.fsync(h.fileno())
                os.replace(tmp, sub)
            A['status'] = ('applied (rerun, ' if is_rerun else 'applied (') + ('lists changed)' if ch else 'none changed)')
        else:
            A['status'] = 'commit dry run: submission.csv untouched, e180lib_dry.csv written'
    except Exception as e:
        A.update(status='failed closed: submission kept', exception=repr(e)[:500], elapsed_s=round(time.time() - t0, 1))
        try:
            json.dump(A, open(aud, 'w'), indent=1, default=str)
        except Exception:
            pass
        if not is_rerun:                     # commit run: a dry artefact must exist even when we fail closed
            try:
                open(dry, 'wb').write(before or b'molecule_id,smiles\n')
            except Exception:
                pass
            # never re-raise: a broken optional arm must not destroy the pipeline's valid submission (11-28)
        print('[e180lib]', A['status'], A.get('exception', ''), flush=True)
        return A
    A['elapsed_s'] = round(time.time() - t0, 1)
    try:
        json.dump(A, open(aud, 'w'), indent=1, default=str)
    except Exception:
        pass
    print('[e180lib]', A, flush=True)
    return A


# self-checks: fusion order both ways, the gates, the list guard, the cosine kernel
_el_d = {'a': [1.0, 0.97], 'b': [0.95, 0.93], 'c': [0.89, 0.89]}
_el_sm = {'a': 'CC(=O)O', 'b': 'CC(=O)N', 'c': 'CCS'}         # distinct metric keys, none in the incumbent
_el_L = ['CCO', 'CCC', 'CCCC']
_el_25 = ['r%d' % i for i in range(25)]                        # a realistic 25-slot incumbent
_el_o, _el_n = _el_fuse(_el_25, _el_d, _el_sm, None, False)[:2]
assert _el_n == 2 and _el_o[:5] == _el_25[:5], _el_o[:7]        # ranks 1-5 are the paying region: untouched
assert _el_o[5:7] == ['CC(=O)O', 'CC(=O)N'] and _el_o[7] == 'r5' and len(_el_o) == 25, _el_o[:9]
assert _el_fuse(_el_L, _el_d, _el_sm, None, False)[:2] == (['CCO', 'CCC', 'CCCC', 'CC(=O)O', 'CC(=O)N'], 2)
assert _el_fuse(_el_L, _el_d, _el_sm, None, True)[:2] == (['CC(=O)O', 'CCO', 'CC(=O)N', 'CCC', 'CCCC'], 2)
assert _el_fuse(['c1ccccc1O'], {'x': [1.0, 0.99]}, {'x': 'Oc1ccccc1'}, None)[0] is None  # same metric key
assert _el_fuse(_el_L, {'c': [1.0, 0.5]}, _el_sm, None)[0] is None                     # below the cosine gate
assert _el_fuse(_el_L, {'a': [1.0, 0.97]}, _el_sm, 'a')[0] is None                  # the annotation is set aside
assert _el_ok(['CCO', 'c1ccccc1']) and not _el_ok([]) and not _el_ok(['CCO', 'CCO']) and not _el_ok(['C;C'])
_el_s = _el_sig([100.0, 150.0, 200.0], [10.0, 20.0, 30.0], 200.0)
assert _el_cos(_el_s, _el_s) == 1.0 and _el_cos(_el_s, _el_sig([400.0], [1.0], 400.0)) == 0.0
assert _el_sig([999.0], [1.0], 100.0) is None                                 # above precursor + 1.0 -> dropped

_EL_NOTEBOOK = __name__ == '__main__'   # notebook cell; exec()/import in a local test passes another __name__
if _EL_NOTEBOOK and _EL_ON:
    _el_rerun = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    _el_root = str(globals().get('ROOT', '/kaggle/working'))
    _el_left = 8.7 * 3600 - (time.time() - float(globals().get('NB_T0', time.time())))
    try:
        if _el_rerun and not bool(globals().get('PIPELINE_DONE')):
            _el_audit = dict(status='pipeline not done: original bytes kept', is_rerun=True)
        elif _el_left < 120:
            _el_audit = dict(status='session time guard: original bytes kept', left_s=round(_el_left),
                             is_rerun=_el_rerun)
        else:
            globals()['_EL_PIPE'] = bool(globals().get('PIPELINE_DONE'))   # fast commit: placeholder, never apply
            _el_audit = el_run(work=_el_root, inp=str(globals().get('INPUT', '/kaggle/input')),
                               is_rerun=_el_rerun, cap_s=min(_EL_CAP_S, max(60.0, _el_left - 120)))
            _el_audit['left_s'] = round(_el_left)
    except Exception as _el_e:
        _el_audit = dict(status='failed closed: original bytes kept', exception=repr(_el_e)[:500],
                         is_rerun=_el_rerun)
        try:
            json.dump(_el_audit, open(os.path.join(_el_root, 'e180lib_audit.json'), 'w'), indent=1, default=str)
        except Exception:
            pass
    _el_audit['is_rerun'] = bool(_el_rerun)          # one flag for every branch: guard, success, failure
    print('[e180lib]', json.dumps(_el_audit, default=str), flush=True)
