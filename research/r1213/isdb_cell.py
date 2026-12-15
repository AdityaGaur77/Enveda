# CASMI26 r1213 ISDB-LOTUS rank-1 vote cell (generated: research/r1213/isdb_core.py + isdb_rule.py; edit those, then rebuild).
_ISV_CORE = r'''
"""ISDB-LOTUS core (r1213): pack loading, query consensus, in-silico cosine, mass window. Pure numpy; shared by the Kaggle cell
(isdb_cell.py embeds this file verbatim) and the offline bench (isdb_bench.py), so bench and cell run the same code."""
import numpy as np

PROTON = 1.007276
TOL = 0.01          # Da; CFM-ID peaks are exact, timsTOF ~5 ppm
TOPQ = 60           # query peaks kept (= vt_core.ps_consensus PS_TOPK)
NEUTRAL = {'[M+H]+': (-PROTON, 'pos'), '[M-H]-': (PROTON, 'neg')}   # ISDB has only these two ion types


class Pack:
    def __init__(self, d):
        import pandas as pd
        m = pd.read_parquet(f'{d}/isdb_meta.parquet')
        o = np.argsort(m['mass'].values)
        self.mass = m['mass'].values[o].astype(np.float64); self.ik = m['ik14'].values[o]; self.smi = m['smiles'].values[o]
        self.spec = {}
        for pol in ('pos', 'neg'):
            z = np.load(f'{d}/isdb_spec_{pol}.npz')
            self.spec[pol] = (dict(zip(z['ik14'].tolist(), range(len(z['ik14'])))), z['off'], z['mz'], z['it'])

    def window(self, M, ppm=10.0):
        """ISDB rows whose neutral mass is within ppm of M -> index array into ik/smi"""
        d = M * ppm * 1e-6
        return np.arange(np.searchsorted(self.mass, M - d), np.searchsorted(self.mass, M + d, 'right'))

    def ref(self, pol, ik):
        idx, off, mz, it = self.spec[pol]; j = idx.get(ik)
        if j is None:
            return None
        a, b = off[j], off[j + 1]; w = np.sqrt(it[a:b].astype(np.float64))
        return mz[a:b].astype(np.float64), w / np.linalg.norm(w)


def consensus(rows):
    """rows: [(precursor_mz, mzs, intensities)] of one molecule and one adduct -> (mz[], unit-norm sqrt weights[]) or None"""
    prec = float(np.median([r[0] for r in rows])); acc = {}
    for _, mz, it in rows:
        mz = np.asarray(mz, np.float64); it = np.asarray(it, np.float64); ok = (mz < prec - 1.5) & (it > 0)
        if not ok.any():
            continue
        for b, v in zip(np.round(mz[ok] / 0.01).astype(np.int64), np.sqrt(it[ok] / it[ok].max())):
            acc[b] = acc.get(b, 0.0) + float(v)
    if len(acc) < 3:
        return None
    b = np.array(sorted(acc)); v = np.array([acc[x] for x in b]); keep = np.sort(np.argsort(-v)[:TOPQ])
    v = v[keep]; return b[keep] * 0.01, v / np.linalg.norm(v)


def cosine(q, r):
    """greedy one-to-one matched cosine of two (mz, unit weights) spectra at TOL"""
    if q is None or r is None:
        return np.nan
    (qm, qw), (rm, rw) = q, r
    lo = np.searchsorted(rm, qm - TOL); hi = np.searchsorted(rm, qm + TOL, 'right'); cand = []
    for i in np.flatnonzero(hi > lo):
        for j in range(lo[i], hi[i]):
            cand.append((qw[i] * rw[j], i, j))
    cand.sort(reverse=True); uq, ur = set(), set(); s = 0.0
    for p, i, j in cand:
        if i in uq or j in ur:
            continue
        uq.add(i); ur.add(j); s += p
    return s


def mol_queries(rows):
    """rows: [(adduct, precursor_mz, mzs, intensities)] of one molecule -> {pol: (neutral mass, consensus)} for [M+H]+ / [M-H]-"""
    out = {}
    for ad, (shift, pol) in NEUTRAL.items():
        g = [(p, m, i) for a, p, m, i in rows if a == ad]
        if g:
            cs = consensus(g)
            if cs is not None:
                out[pol] = (float(np.median([x[0] for x in g])) + shift, cs)
    return out


def isdb_cos(pack, q, ik):
    """best cosine of a molecule's queries against the ISDB spectra of structure ik (nan = not covered)"""
    best = np.nan
    for pol, (_, cs) in q.items():
        v = cosine(cs, pack.ref(pol, ik))
        if np.isfinite(v) and not (best >= v):
            best = v
    return best
'''

# ===== ours (r1213): ISDB-LOTUS RANK-1 VOTE (ISV) =====
# Insert as a NEW cell right AFTER the neural rank-1 swap cell (p531r2b cell 41) and BEFORE the v66ag proof cell (42).
# Rule (one rank-1 swap per fired list, the old leader goes to rank 2, every other rank and list unchanged):
#   list leader has NO ISDB-LOTUS in-silico spectrum for the query's ion mode ([M+H]+ -> pos, [M-H]- -> neg)
#   challenger = a rank 2..ISV_K candidate of the final list with the SAME formula and another metric key, that HAS an ISDB spectrum
#   with cosine >= ISV_C to the query (greedy matched cosine, 0.01 Da, sqrt weights, precursor region dropped)
#   near-tie: e160 neural z-sum (.48 V10 .22 V9 .16 CP .14 V11, z over the final top 25) of challenger >= leader's - ISV_DZ
#   skip: library-matched lists (library_max >= ISV_LIB_GUARD), lists the r2b swap already changed, placeholder SMILES
#   cap: the ISV_CAP fired lists with the highest cosine.
# Bench (research/r1213/ISDB_FOR_MAIN.md, 195 leak-free timsTOF NP lists): 32 fires, 16 fix, 3 hurt, +8.95 MRR units; BUT the
# same rule WITHOUT any cosine (pure 'in ISDB/LOTUS' flip) gives +11.2 -> this probe measures the LOTUS-membership flip on the
# hidden set, gated by a real in-silico spectrum match.
# Fail-safe: any error / missing pack / missing e160 state / time guard / no fire -> submission.csv byte-identical (rerun).
# Commit (placeholder lists): dry run, raises on code errors, runs the pack self-test, writes isdb_dryrun.csv + isdb_audit.json.
ISV_ON = True
ISV_K = 5
ISV_C = 0.30
ISV_DZ = 1.0
ISV_CAP = 15
ISV_LIB_GUARD = 0.825
ISV_START_MAX_H = 8.85
ISV_PACK = '/kaggle/input/casmi26-isdb-lotus-pack'     # isdb_meta.parquet, isdb_spec_pos.npz, isdb_spec_neg.npz (45 MB)
import glob as _isg, json as _isj, math as _ism, os as _iso, time as _ist, traceback as _istb
import numpy as _isnp
import pandas as _ispd
_isv = {}
exec(_ISV_CORE, _isv)


class _ISVAbort(Exception):
    pass


def _isv_pack_dir():
    for d in [ISV_PACK] + [_iso.path.dirname(p) for p in _isg.glob('/kaggle/input/**/isdb_meta.parquet', recursive=True)]:
        if _iso.path.isfile(_iso.path.join(d, 'isdb_meta.parquet')):
            return d
    return None


def _isv_selftest(P):
    """pack sanity + cosine identity (raises on failure)"""
    n = (len(P.ik), len(P.spec['pos'][0]), len(P.spec['neg'][0]))
    assert n == (150455, 149141, 148802), n
    k = P.ik[len(P.ik) // 2]
    for pol in ('pos', 'neg'):
        r = P.ref(pol, k)
        if r is not None:
            assert abs(_isv['cosine'](r, r) - 1.0) < 1e-6
    w = P.window(float(P.mass[1000]), 10)
    assert 1000 in set(w.tolist())
    return dict(structures=n[0], pos=n[1], neg=n[2])


def _isv_run(work='/kaggle/working', g=None):
    g = globals() if g is None else g
    rerun = bool(g.get('IS_RERUN')); t0 = _ist.time()
    el = (t0 - float(g.get('NB_T0', t0))) / 3600
    sub_path = _iso.path.join(work, 'submission.csv')
    sub = _ispd.read_csv(sub_path, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ['molecule_id', 'smiles'], list(sub.columns)
    ids = [str(m) for m in sub.molecule_id]
    audit = dict(rerun=rerun, session_h=round(el, 3), K=ISV_K, C=ISV_C, DZ=ISV_DZ, cap=ISV_CAP, lib_guard=ISV_LIB_GUARD, molecules=len(ids))
    picks, reason, fires = {}, None, []
    try:
        if not ISV_ON:
            raise _ISVAbort('ISV_ON False')
        if rerun and el > ISV_START_MAX_H:
            raise _ISVAbort(f'session {el:.2f} h > {ISV_START_MAX_H} h')
        d = _isv_pack_dir()
        if d is None:
            raise RuntimeError('ISDB pack not attached')
        P = _isv['Pack'](d); audit['pack'] = _isv_selftest(P)
        S = g.get('_C2_E160_STATE')
        if not isinstance(S, dict):
            raise RuntimeError('e160 state missing (_C2_E160_STATE)')
        N = [S.get(n) or {} for n in g['_C2_NEURAL']]
        formula, key = g['_c2_chem']()
        from rdkit import Chem
        def ik(s):
            try:
                m = Chem.MolFromSmiles(s); return Chem.MolToInchiKey(m)[:14] if m is not None else None
            except Exception:
                return None
        lib = g['_c2_libmax'](work, g)
        guard = ISV_LIB_GUARD if rerun else None
        pre = g['_c2_lists'](_iso.path.join(work, 'submission_pre_c2probe.csv'))      # lists before the r2b swap (if it wrote)
        T = _ispd.read_parquet(_iso.path.join(str(g['COMP']), 'test.parquet'),
                               columns=['molecule_id', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'])
        Tg = {str(k): v for k, v in T.groupby('molecule_id')}
        st = dict(lists=0, no_query=0, lib_guarded=0, r2b_changed=0, leader_covered=0, no_challenger=0, eligible=0)
        lam = (0.48, 0.22, 0.16, 0.14)
        for mid, x in zip(ids, sub.smiles):
            L = list(dict.fromkeys(t for t in x.split(';') if t))[:25]
            if len(L) < 2 or L[0] in g['_C2_BAD']:
                continue
            st['lists'] += 1
            if guard is not None and lib.get(mid, 0.0) >= guard:
                st['lib_guarded'] += 1; continue
            if pre and pre.get(mid) and pre[mid][:1] != L[:1]:
                st['r2b_changed'] += 1; continue
            tg = Tg.get(mid)
            q = _isv['mol_queries']([(r.adduct, r.precursor_mz, r.ms2_mzs, r.ms2_normalized_intensities) for r in tg.itertuples()]) if tg is not None else {}
            if not q:
                st['no_query'] += 1; continue
            kl = ik(L[0])
            if kl is None or _ism.isfinite(_isv['isdb_cos'](P, q, kl)):
                st['leader_covered'] += 1; continue
            fl = formula(L[0]); mk = key(L[0])
            Z = [g['_c2_z'](L, dd.get(mid) or {}) for dd in N]
            def fz(s):
                v = [(l, z[s]) for l, z in zip(lam, Z) if _ism.isfinite(z.get(s, _ism.nan))]
                return sum(l * z for l, z in v) / sum(l for l, _ in v) if v else _ism.nan
            fl0 = fz(L[0]); best = None
            for j, c in enumerate(L[1:ISV_K], start=2):
                if c in g['_C2_BAD'] or not fl or formula(c) != fl or key(c) in (None, mk):
                    continue
                kc = ik(c); v = _isv['isdb_cos'](P, q, kc) if kc else _ism.nan
                if not (_ism.isfinite(v) and v >= ISV_C):
                    continue
                fc = fz(c)
                if _ism.isfinite(fl0) and _ism.isfinite(fc) and fc < fl0 - ISV_DZ:
                    continue
                if best is None or v > best[0]:
                    best = (v, c, j, fc - fl0 if _ism.isfinite(fc) and _ism.isfinite(fl0) else None)
            if best is None:
                st['no_challenger'] += 1; continue
            st['eligible'] += 1
            fires.append(dict(mid=mid, lead=L[0], chal=best[1], rank=best[2], cos=round(best[0], 4),
                              dz=None if best[3] is None else round(best[3], 3), lib=round(lib.get(mid, 0.0), 4)))
        fires.sort(key=lambda e: (-e['cos'], e['mid']))
        audit.update(stats=st, fired=fires[:ISV_CAP])
        if not fires:
            raise _ISVAbort('no molecule fired')
        for e in fires[:ISV_CAP]:
            picks[e['mid']] = (e['lead'], e['chal'])
    except _ISVAbort as ex:
        reason = str(ex)
    except Exception:
        if not rerun:
            raise
        reason = 'error: ' + _istb.format_exc()[-1500:]
    if reason is not None:
        picks = {}
    def swap(m, x):
        if m not in picks:
            return x
        L = [t for t in x.split(';') if t]; lead, chal = picks[m]
        assert L[0] == lead and chal in L[1:], (m, lead, chal)
        return ';'.join([chal, lead] + [t for t in L[1:] if t != chal])
    res = sub.assign(smiles=[swap(m, x) for m, x in zip(ids, sub.smiles)])
    for a, b in zip(sub.smiles, res.smiles):
        assert sorted(a.split(';')) == sorted(b.split(';'))
    audit.update(changed=int(sum(a != b for a, b in zip(sub.smiles, res.smiles))), reason=reason, seconds=round(_ist.time() - t0, 1))
    assert audit['changed'] == len(picks)
    _isj.dump(audit, open(_iso.path.join(work, 'isdb_audit.json'), 'w'), indent=1, default=str)
    if not rerun:
        res.to_csv(_iso.path.join(work, 'isdb_dryrun.csv'), index=False)
        print(f'[isv] commit dry run ok (submission.csv unchanged): would fire {len(picks)} | {reason} | {_isj.dumps(audit.get("stats"))} | pack {audit.get("pack")}', flush=True)
        return audit
    if not picks:
        print(f'[isv] NO CHANGE (list kept): {reason}', flush=True)
        return audit
    sub.to_csv(_iso.path.join(work, 'submission_pre_isv.csv'), index=False)
    tmp = sub_path + '.isv_tmp'; res.to_csv(tmp, index=False)
    assert _ispd.read_csv(tmp, dtype=str, keep_default_na=False).equals(res)
    _iso.replace(tmp, sub_path)
    print(f'[isv] swap written: fires {len(picks)} | {_isj.dumps(audit["stats"])}', flush=True)
    for e in audit['fired']:
        print('[isv]', _isj.dumps(e, default=str), flush=True)
    return audit


if __name__ != 'isv_test':
    try:
        _isv_run()
    except Exception:
        _istb.print_exc()
        if not IS_RERUN:
            raise
        print('[isv] unexpected error: submission.csv left unchanged', flush=True)
