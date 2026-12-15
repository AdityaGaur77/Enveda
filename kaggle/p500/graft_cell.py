# ===== ours: GRAFT - class-3 generator + consensus rule (runs after the virtual tier) =====
# Class-3 answers are in no database. graft builds them: for each test molecule, the 20 train-library molecules whose
# spectra match best (modified cosine) are "parents"; graft swaps ONE substituent of a parent for a natural-product group
# of the right mass (analysis/graft/graft.py, substituent library mined from 154k COCONUT/LOTUS structures).
# The signal is CONSENSUS: the truth is rebuilt from many parents (panel mean 4.5-6.7), a wrong product from ~1.25.
#   rank 1: the top consensus product (parents 1-6) when n_parents >= 4 and library count >= 1e4
#           (250 enveda-np-examples hidden from the library: right 10.4 %, wrong new 0.4 %, wrong in-list 3.2 %)
#   rank 2: n_parents >= 3 and library count >= 1e4, when rank 1 did not fire
# Skipped: molecules with a library match (pipeline library_max >= 0.825 or an ExtLib change) and molecules whose list
# already holds a parent's structure with modified cosine >= 0.8 (class 1/2: the library knows the answer).
# Target mass = precursor m/z minus the adduct mass (median over the query spectra), 5 ppm. Fails closed: any error keeps submission.csv.
import os, sys, json, time, glob, uuid, io, csv
import numpy as np, pandas as pd

_GR_ON = True
_GR_K = 20
_GR_SIB = False          # True: solved test molecules (library match) lend rank-1 structure + test spectra as parents
_GR_SIM = False         # True: union of measured + simulated parents (panel: right rank 1 10.4 % -> 17.2 %, wrong new 0.4 -> 0.8 %)
_GR_NOSELF = False       # True: drop the query's OWN duplicate (modcos >= 0.999, the same-formula enveda-180 decoy) before the class-1 guard
_GR_R1 = (4, 4.0)
_GR_R2 = (3, 4.0)
_GR_CAPS = ((3, 15), (6, 10), (20, 6))
_GR_PPM = 5.0
_GR_CAP_S = 3600.0
_GR_PROCS = max(1, min(4, os.cpu_count() or 1))
_GR = {}


def _gr_find(pattern, inp):
    hits = sorted(glob.glob(f'{inp}/**/{pattern}', recursive=True), key=len)
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


def _gr_prep(mz, it, prec, topn=30):
    mz = np.asarray(mz, np.float64); it = np.asarray(it, np.float64)
    ok = (mz < prec - 0.8) & (it > 0); mz, it = mz[ok], it[ok]
    if len(mz) > topn:
        ix = np.argpartition(-it, topn)[:topn]; mz, it = mz[ix], it[ix]
    o = np.argsort(mz); mz, it = mz[o], np.sqrt(it[o])
    if len(mz):
        it = it / np.linalg.norm(it)
    return mz.astype(np.float32), it.astype(np.float32)


def _gr_modcos(ma, wa, pa, mb, wb, pb, tol=0.02):
    """greedy modified cosine (same pairing as analysis/siteloc/retrieve.modcos)"""
    d = pa - pb
    x = ma[:, None].astype(np.float64) - mb[None, :]
    i, j = np.nonzero((np.abs(x) <= tol) | (np.abs(x - d) <= tol))
    if not len(i):
        return 0.0
    sc = wa[i].astype(np.float64) * wb[j]; o = np.argsort(-sc, kind='stable')
    ua, ub, s = set(), set(), 0.0
    for t in o:
        a, b = i[t], j[t]
        if a not in ua and b not in ub:
            ua.add(a); ub.add(b); s += sc[t]
    return s


def _gr_vecs(mzl, wl, precl, nb=25000, nlmax=400.0):
    import scipy.sparse as sp
    rows, cols, vals, nr, nc, nv = [], [], [], [], [], []
    for r, (mz, w, p) in enumerate(zip(mzl, wl, precl)):
        rows.append(np.full(len(mz), r)); cols.append(np.minimum((mz * 10).astype(np.int64), nb - 1)); vals.append(w)
        nl = p - mz; k = nl < nlmax
        nr.append(np.full(k.sum(), r)); nc.append((nl[k] * 10).astype(np.int64)); nv.append(w[k])
    n = len(mzl)
    F = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, nb), dtype=np.float32)
    N = sp.csr_matrix((np.concatenate(nv), (np.concatenate(nr), np.concatenate(nc))), shape=(n, int(nlmax * 10) + 1), dtype=np.float32)
    nn = np.sqrt(np.asarray(N.multiply(N).sum(1)).ravel()); nn[nn == 0] = 1
    return F, sp.diags(1 / nn).dot(N).tocsr()


def _gr_key(smi):
    from rdkit import Chem
    try:
        m = Chem.MolFromSmiles(smi); Chem.RemoveStereochemistry(m)
        return Chem.MolToInchiKey(m)[:14] or None
    except Exception:
        return None


def _gr_job(j):
    """(mid, target, parents [(prank, smiles, modcos)]) -> list of product dicts (n_parents counted over all parents)"""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Descriptors import ExactMolWt
    RDLogger.DisableLog('rdApp.*')
    GR, lib = _GR['mod'], _GR['lib']
    mid, target, parents = j
    tol = _GR_PPM * 1e-6 * target; out = {}
    for prank, psmi, modcos in parents:
        pm = Chem.MolFromSmiles(psmi)
        if pm is None:
            continue
        delta = target - ExactMolWt(pm)
        gp = GR.graft(psmi, delta, lib, tol=tol, top_per_site=6, max_products=300)
        if abs(delta) <= tol:
            have = {x[0] for x in gp}
            gp = sorted(gp + [x for x in GR.graft_iso(psmi, lib) if x[0] not in have], key=lambda x: -x[1])[:300]
        cap = next(c for k, c in _GR_CAPS if prank <= k) if prank <= _GR_CAPS[-1][0] else 0
        for smi, sc, edit in gp[:cap]:
            k = _gr_key(smi)
            if k is None:
                continue
            if k in out:
                out[k]['n_parents'] += 1
                continue
            out[k] = dict(mid=mid, key=k, smiles=smi, prank=prank, p_modcos=modcos, n_parents=1, gscore=float(sc))
    return list(out.values())


def _gr_parse(raw):
    rd = csv.reader(io.StringIO(raw.decode('utf-8')))
    assert next(rd) == ['molecule_id', 'smiles']
    return {r[0]: r[1].split(';') for r in rd}


def gr_run(work='/kaggle/working', inp='/kaggle/input', is_rerun=True, cap_s=_GR_CAP_S, procs=_GR_PROCS, limit=0):
    t0 = time.time(); deadline = t0 + cap_s
    audit = dict(status='started', molecules=0, protected=0, queried=0, with_parents=0, class12_skip=0, scored=0,
                 rank1=0, rank2=0, changed=0)
    sub_path = os.path.join(work, 'submission.csv')
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem.Descriptors import ExactMolWt
        RDLogger.DisableLog('rdApp.*')
        gdir = os.path.dirname(_gr_find('graft_lib.npz', inp))
        sys.path.insert(0, gdir)
        import graft as GRM
        _GR.update(mod=GRM, lib=GRM.SubLib(os.path.join(gdir, 'sublib.parquet'), cmin=3))
        before = open(sub_path, 'rb').read(); lists = _gr_parse(before); audit['molecules'] = len(lists)
        # protection: the library already knows these
        prot = set()
        ev, pre = os.path.join(work, 'frozen_candidate_evidence.parquet'), os.path.join(work, 'submission_pre_apex_extlib.csv')
        if os.path.exists(ev):
            lm = pd.read_parquet(ev, columns=['molecule_id', 'library_max']).groupby('molecule_id').library_max.max()
            prot |= set(lm.index[lm >= 0.825].astype(str))
        if os.path.exists(pre):
            pr = dict(pd.read_csv(pre, dtype=str, keep_default_na=False).values)
            prot |= {m for m, L in lists.items() if pr.get(m, ';'.join(L)).split(';')[0] != L[0]}
        if is_rerun:
            assert os.path.exists(ev), 'library evidence missing'
        audit['protected'] = len(prot & set(lists))
        todo = [m for m in lists if m not in prot]
        sib_src = sorted(prot & set(lists))
        if _GR_SIB and not is_rerun and not sib_src:      # commit run (no library evidence): exercise the path on 30 molecules
            sib_src, todo = todo[:30], todo[30:]
        if limit:
            todo = todo[:limit]
        test_all = pd.read_parquet(_gr_find('test.parquet', inp) if not os.path.isfile(os.path.join(inp, 'test.parquet')) else os.path.join(inp, 'test.parquet'))
        test = test_all[test_all.molecule_id.astype(str).isin(set(todo))]
        SIB = {}                                           # adduct -> [(smiles, mz, w, prec)]
        if _GR_SIB:
            for mid, g in test_all[test_all.molecule_id.astype(str).isin(set(sib_src))].groupby('molecule_id', sort=False):
                for r in g.head(4).itertuples():
                    mz, w = _gr_prep(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz))
                    if len(mz) >= 3:
                        SIB.setdefault(r.adduct, []).append((lists[str(mid)][0], mz, w, float(r.precursor_mz)))
            audit['sib_spectra'] = sum(map(len, SIB.values()))
        Q = []
        for mid, g in test.groupby('molecule_id', sort=False):
            vc = g.adduct.value_counts()
            ad = '[M+H]+' if '[M+H]+' in vc.index else ('[M-H]-' if '[M-H]-' in vc.index else vc.index[0])
            for r in g[g.adduct == ad].head(3).itertuples():
                mz, w = _gr_prep(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz))
                if len(mz) >= 3:
                    Q.append(dict(mid=str(mid), adduct=ad, prec=float(r.precursor_mz), mz=mz, w=w))
        Q = pd.DataFrame(Q); audit['queried'] = int(Q.mid.nunique()) if len(Q) else 0
        # target neutral mass from the precursor (panel: same accuracy as the exact mass, right rank 1 0.208 vs 0.212)
        AM = {'[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823,
              '[M+CH2O2-H]-': 44.998201, '[M+K]+': 38.963158, '[M-H2O+H]+': -17.003289, '[M+Cl]-': 34.969402}
        TM = {m: float(np.median(g.prec)) - AM[g.adduct.iloc[0]] for m, g in Q.groupby('mid') if g.adduct.iloc[0] in AM} if len(Q) else {}
        L = np.load(os.path.join(gdir, 'graft_lib.npz'))
        lk, la, lp, off, lmz, lw = L['key'], L['adduct'], L['prec'], L['off'], L['mz'], L['w']
        K = pd.read_parquet(os.path.join(gdir, 'graft_keys.parquet')); ksmi = K.smiles.values
        ADD = ['[M+H]+', '[M-H]-', '[M+Na]+', '[M+NH4]+', '[M+CH2O2-H]-', '[M+K]+', '[M-H2O+H]+', '[M+Cl]-', '[M-2H2O+H]+', '[M-H2O-H]-']
        res = []
        for ad, qg in (Q.groupby('adduct') if len(Q) else []):
            if ad not in ADD:
                continue
            rows = np.where(la == ADD.index(ad))[0]
            if not len(rows):
                continue
            LF, LN = _gr_vecs([lmz[off[i]:off[i + 1]] for i in rows], [lw[off[i]:off[i + 1]] for i in rows], lp[rows])
            LFt, LNt = LF.T.tocsr(), LN.T.tocsr(); del LF, LN
            qg = qg.reset_index(drop=True); QF, QN = _gr_vecs(list(qg.mz), list(qg.w), qg.prec.values); prow = lp[rows]
            for c0 in range(0, len(qg), 32):
                assert time.time() < deadline, 'graft retrieval over budget'
                sl = slice(c0, min(c0 + 32, len(qg)))
                Sc = (QF[sl] @ LFt).toarray() + (QN[sl] @ LNt).toarray()
                for qi in range(sl.start, sl.stop):
                    q = qg.iloc[qi]; s = Sc[qi - sl.start]; s[np.abs(prow - q.prec) > 300] = -1
                    kk = min(300, len(s) - 1); top = np.argpartition(-s, kk)[:kk]; top = top[s[top] > 0]
                    for jx in top:
                        li = rows[jx]
                        res.append((q.mid, int(lk[li]), _gr_modcos(q.mz, q.w, q.prec, lmz[off[li]:off[li + 1]], lw[off[li]:off[li + 1]], lp[li])))
        sib_smi = []
        for ad, qg in (Q.groupby('adduct') if len(Q) and SIB else []):
            for smi, mz, w, p in SIB.get(ad, []):
                sib_smi.append(smi); kid = -len(sib_smi)        # negative kid = sibling
                for q in qg.itertuples():
                    if abs(q.prec - p) <= 300:
                        res.append((q.mid, kid, _gr_modcos(q.mz, q.w, q.prec, mz, w, p)))
            assert time.time() < deadline, 'graft sibling retrieval over budget'
        R = pd.DataFrame(res, columns=['mid', 'kid', 'modcos']).sort_values('modcos', ascending=False).drop_duplicates(['mid', 'kid'])
        R = R.groupby('mid').head(_GR_K * 2).copy(); R['psmiles'] = [ksmi[k] if k >= 0 else sib_smi[-k - 1] for k in R.kid.values]
        audit['sib_parents'] = int((R.kid < 0).sum())
        R['pkey'] = [_gr_key(s) for s in R.psmiles]
        R = R.dropna(subset=['pkey']).drop_duplicates(['mid', 'pkey'])
        if _GR_NOSELF:   # every visible test spectrum IS an enveda-180 train row: its own duplicate sits at modcos 1.0 and
            _ns = R.modcos < 0.999               # tripped the class-1 guard on 395/400 molecules (graft_audit: class12_skip 395,
            audit['self_parents_dropped'] = int((~_ns).sum())   # meas_best_ge095 395, best_parent_modcos_median 1.0, scored 5)
            R = R[_ns].copy()
        R['prank'] = R.groupby('mid').cumcount() + 1; R = R[R.prank <= _GR_K]
        audit['meas_best_ge095'] = int((R.groupby('mid').modcos.max() >= 0.95).sum())
        sim_path = os.path.join(gdir, 'graft_simlib.npz')
        if _GR_SIM and os.path.isfile(sim_path) and len(Q):
            # simulated GLACIER [M+H]+ spectra of 335k COCONUT structures; union = measured 1-10 / sim 1-10 interleaved
            Z = np.load(sim_path); so, sb, sp_, soff, smz, sw = Z['soff'], Z['sbytes'], Z['prec'], Z['off'], Z['mz'], Z['w']
            qh = Q[Q.adduct == '[M+H]+'].reset_index(drop=True); sres = []
            if len(qh):
                SF, SN = _gr_vecs([smz[soff[i]:soff[i + 1]] for i in range(len(sp_))], [sw[soff[i]:soff[i + 1]] for i in range(len(sp_))], sp_)
                SFt, SNt = SF.T.tocsr(), SN.T.tocsr(); del SF, SN
                QF, QN = _gr_vecs(list(qh.mz), list(qh.w), qh.prec.values)
                for c0 in range(0, len(qh), 32):
                    assert time.time() < deadline, 'graft sim retrieval over budget'
                    sl = slice(c0, min(c0 + 32, len(qh)))
                    Sc = (QF[sl] @ SFt).toarray() + (QN[sl] @ SNt).toarray()
                    for qi in range(sl.start, sl.stop):
                        q = qh.iloc[qi]; s = Sc[qi - sl.start]; s[np.abs(sp_ - q.prec) > 300] = -1
                        top = np.argpartition(-s, 300)[:300]; top = top[s[top] > 0]
                        for jx in top:
                            sres.append((q.mid, int(jx), _gr_modcos(q.mz, q.w, q.prec, smz[soff[jx]:soff[jx + 1]], sw[soff[jx]:soff[jx + 1]], sp_[jx])))
            if sres:
                S2 = pd.DataFrame(sres, columns=['mid', 'kid', 'modcos']).sort_values('modcos', ascending=False).drop_duplicates(['mid', 'kid'])
                S2 = S2.groupby('mid').head(20).copy(); S2['psmiles'] = [bytes(sb[so[k]:so[k + 1]]).decode('ascii') for k in S2.kid]
                S2['pkey'] = [_gr_key(s) for s in S2.psmiles]
                S2 = S2.dropna(subset=['pkey']).drop_duplicates(['mid', 'pkey'])
                S2['prank'] = S2.groupby('mid').cumcount() + 1
                U = pd.concat([R[R.prank <= 10].assign(prank=lambda d: 2 * d.prank - 1, src='m'),
                               S2[S2.prank <= 10].assign(prank=lambda d: 2 * d.prank, src='s')])
                U = U.sort_values(['mid', 'prank']).drop_duplicates(['mid', 'pkey'])
                U['prank'] = U.groupby('mid').cumcount() + 1
                audit['sim_mols'] = int(S2.mid.nunique())
                R = U
        audit['with_parents'] = int(R.mid.nunique())
        jobs, lkeys = [], {}
        for mid, g in R.groupby('mid', sort=False):
            L0 = lists[mid]; lkeys[mid] = [_gr_key(x) for x in L0]
            near = set(g[g.modcos >= 0.8].pkey)
            gm = g[g.src == 'm'] if 'src' in g else g          # the class-1 guard reads measured spectra only
            if (len(gm) and gm.modcos.max() >= 0.95) or near & set(k for k in lkeys[mid] if k):   # a library spectrum (almost) matches: class 1/2
                audit['class12_skip'] += 1; continue
            if mid not in TM:
                continue
            jobs.append((mid, TM[mid], list(zip(g.prank, g.psmiles, g.modcos))))
        PR = []
        if jobs and procs == 1:
            for j in jobs:
                PR += _gr_job(j)
                assert time.time() < deadline, 'graft generation over budget'
        elif jobs:
            import multiprocessing as mp
            with mp.get_context('fork' if sys.platform != 'win32' else 'spawn').Pool(procs) as pool:
                for p in pool.imap_unordered(_gr_job, jobs, chunksize=2):
                    PR += p
                    assert time.time() < deadline, 'graft generation over budget'
        PR = pd.DataFrame(PR); audit['scored'] = int(PR.mid.nunique()) if len(PR) else 0
        out = {m: list(L) for m, L in lists.items()}
        if len(PR):
            top = PR[PR.prank <= 6].sort_values(['mid', 'n_parents', 'p_modcos'], ascending=[True, False, False]).groupby('mid').head(1)
            audit['top_n_parents'] = {int(k): int(v) for k, v in top.n_parents.clip(upper=8).value_counts().sort_index().items()}
            audit['top_gscore_ge4'] = int((top.gscore >= 4).sum())
            audit['best_parent_modcos_median'] = round(float(R[R.prank == 1].modcos.median()), 3)
            for r in top.itertuples():
                pos = 1 if (r.n_parents >= _GR_R1[0] and r.gscore >= _GR_R1[1]) else (2 if (r.n_parents >= _GR_R2[0] and r.gscore >= _GR_R2[1]) else 0)
                if not pos:
                    continue
                L0, ks = out[r.mid], lkeys[r.mid]
                if ks and ks[0] == r.key:
                    continue                                    # already rank 1
                rest = [x for x, k in zip(L0, ks) if k != r.key]
                new = (rest[:pos - 1] + [r.smiles] + rest[pos - 1:])[:25]
                if new != L0:
                    out[r.mid] = new; audit['rank1' if pos == 1 else 'rank2'] += 1
        changed = sum(out[m] != lists[m] for m in lists); audit['changed'] = changed
        if changed:
            assert all(1 <= len(v) <= 25 and len(set(v)) == len(v) and all(x and ';' not in x for x in v) for v in out.values())
            st = io.StringIO(newline=''); w = csv.writer(st, lineterminator='\n'); w.writerow(['molecule_id', 'smiles'])
            w.writerows((m, ';'.join(out[m])) for m in lists)
            after = st.getvalue().encode('utf-8'); assert list(_gr_parse(after)) == list(lists)
            assert open(sub_path, 'rb').read() == before, 'submission changed concurrently'
            open(os.path.join(work, 'submission_pre_graft.csv'), 'wb').write(before)
            tmp = sub_path + '.graft_' + uuid.uuid4().hex
            with open(tmp, 'wb') as h:
                h.write(after); h.flush(); os.fsync(h.fileno())
            os.replace(tmp, sub_path)
        audit['status'] = 'applied'
    except Exception as e:
        audit.update(status='failed closed: submission kept', exception=repr(e)[:500])
        if not is_rerun:
            raise
    audit['elapsed_s'] = round(time.time() - t0, 1)
    try:
        json.dump(audit, open(os.path.join(work, 'graft_audit.json'), 'w'), indent=1)
    except Exception:
        pass
    print('[graft]', audit, flush=True)
    return audit


_GR_NOTEBOOK = __name__ == '__main__'   # notebook cell; exec() in a local test passes another __name__
if _GR_NOTEBOOK and _GR_ON:
    _gr_audit = gr_run(is_rerun=bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False)))
