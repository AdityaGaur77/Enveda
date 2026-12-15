# ===== NETSWAP: hard rank-1/2 swap from linked test molecules (research helper R6, research/r1211/R6_FOR_MAIN.md) =====
# Put this cell LAST on kaggle/p531r2b (after cell 41). Links = the N1C edge rule (cell_15): same adduct, modified cosine
# >= NET_TAU, >= 6 matched peaks; here only links with a precursor shift > 0.5 Da (an edit, not an isomer).
# Molecule A swaps ranks 1<->2 when, for some linked molecule B with current rank 1 b1:
#   DER: b1 and A's rank 2 differ by an additive edit (the lighter one is a substructure of the heavier one) and
#        A's rank 1 does not; or
#   SIM: Tanimoto(rank 2, b1) >= 0.6 and > Tanimoto(rank 1, b1) + 0.2.
# Skipped: library_max >= 0.825, lists whose rank 1 cell 41 already changed. Any error: submission.csv unchanged.
# Bench (1,236 NON-example library lists, after an N1C rerank): 14 fires, 8 rescues / 1 break, +3.5 units,
# shuffled-link p95 +0.5, both halves positive; TAU 0.7: 8 fires 6/1.
NET_ON, NET_TAU, NET_CAP, NET_LIB = True, 0.60, 30, 0.825


def _net_run(work='/kaggle/working', test_path=None):
    import glob, os
    import numpy as np
    import pandas as pd
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    if test_path is None:
        comp = str(globals().get('COMP', '/kaggle/input'))
        test_path = os.path.join(comp, 'test.parquet')
        if not os.path.exists(test_path):
            test_path = sorted(glob.glob('/kaggle/input/**/test.parquet', recursive=True), key=len)[0]
    te = pd.read_parquet(test_path, columns=['molecule_id', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'])
    sub_path = os.path.join(work, 'submission.csv')
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    L = {m: [x for x in s.split(';') if x] for m, s in zip(sub.molecule_id.astype(str), sub.smiles)}
    ev = os.path.join(work, 'frozen_candidate_evidence.parquet')
    lm = (pd.read_parquet(ev, columns=['molecule_id', 'library_max']).groupby('molecule_id').library_max.max().to_dict()
          if os.path.exists(ev) else {})
    pre = os.path.join(work, 'submission_pre_c2probe.csv')
    c2 = {}
    if os.path.exists(pre):
        p = pd.read_csv(pre, dtype=str, keep_default_na=False)
        c2 = {m: s.split(';')[0] for m, s in zip(p.molecule_id.astype(str), p.smiles)}
    SP = {}                                     # spectra prepared exactly as cell_15 (N1C)
    for (m, ad), g in te.assign(_m=te.molecule_id.astype(str)).groupby(['_m', 'adduct']):
        if m not in L:
            continue
        pr = float(np.median(pd.to_numeric(g.precursor_mz, errors='coerce')))
        mz = np.concatenate([np.asarray(x, float) for x in g.ms2_mzs])
        it = np.concatenate([np.asarray(x, float) / max(float(np.max(x)) if len(x) else 1.0, 1e-9) for x in g.ms2_normalized_intensities])
        k = mz < pr - 1.5
        mz, it = mz[k], it[k]
        if not len(mz):
            continue
        u, inv = np.unique(np.round(mz, 2), return_inverse=True)
        w = np.zeros(len(u)); np.maximum.at(w, inv, it)
        o = np.argsort(-w)[:120]; u, w = u[o], np.sqrt(w[o]); oo = np.argsort(u)
        SP.setdefault(m, {})[str(ad)] = (u[oo], (w / max(np.linalg.norm(w), 1e-12))[oo], pr)

    def mcos(a, b):
        (ma, ia, pa), (mb, ib, pb) = a, b
        sh = pa - pb
        if abs(sh) > 200.0:
            return 0.0, 0
        cand = []
        for off in (0.0, sh):
            lo = np.searchsorted(mb, ma - off - 0.0101, 'left'); hi = np.searchsorted(mb, ma - off + 0.0101, 'right')
            for i in range(len(ma)):
                for j in range(lo[i], hi[i]):
                    cand.append((ia[i] * ib[j], i, j))
        cand.sort(reverse=True); ui, uj, s, n = set(), set(), 0.0, 0
        for v, i, j in cand:
            if i in ui or j in uj:
                continue
            ui.add(i); uj.add(j); s += v; n += 1
        return s, n

    K = sorted(SP); NB = {}
    for x in range(len(K)):
        for y in range(x + 1, len(K)):
            shared = set(SP[K[x]]) & set(SP[K[y]])
            if not shared or min(abs(SP[K[x]][a][2] - SP[K[y]][a][2]) for a in shared) <= 0.5:
                continue
            best = None
            for ad in shared:
                s, n = mcos(SP[K[x]][ad], SP[K[y]][ad])
                if n >= 6 and s >= NET_TAU and (best is None or s > best):
                    best = s
            if best is not None:
                NB.setdefault(K[x], []).append(K[y]); NB.setdefault(K[y], []).append(K[x])
    MOL, FP = {}, {}

    def mol(s):
        if s not in MOL:
            MOL[s] = Chem.MolFromSmiles(s); FP[s] = gen.GetFingerprint(MOL[s]) if MOL[s] is not None else None
        return MOL[s]

    def contains(x, y):
        mx, my = mol(x), mol(y)
        if mx is None or my is None:
            return False
        big, small = (mx, my) if mx.GetNumHeavyAtoms() >= my.GetNumHeavyAtoms() else (my, mx)
        return big.GetNumHeavyAtoms() > small.GetNumHeavyAtoms() and big.HasSubstructMatch(small)

    def tani(x, y):
        mol(x); mol(y)
        return DataStructs.TanimotoSimilarity(FP[x], FP[y]) if FP[x] is not None and FP[y] is not None else 0.0

    cur = {m: list(v) for m, v in L.items()}      # decisions read the lists as they are before this cell
    fires = []
    for a, nb in NB.items():
        lst = cur[a]
        if len(lst) < 2 or lm.get(a, 0.0) >= NET_LIB or (a in c2 and c2[a] != lst[0]):
            continue
        a1, a2 = lst[0], lst[1]
        why = None
        for b in nb:
            if not cur.get(b):
                continue
            b1 = cur[b][0]
            if contains(a2, b1) and not contains(a1, b1):
                why = ('der', b); break
            t2, t1 = tani(a2, b1), tani(a1, b1)
            if t2 >= 0.6 and t2 > t1 + 0.2:
                why = ('sim', b); break
        if why:
            fires.append((a, why))
    fires = fires[:NET_CAP]
    print(f'[net] linked {len(NB)} of {len(L)}, fired {len(fires)}', fires, flush=True)
    if fires:
        sub.to_csv(os.path.join(work, 'submission_pre_net.csv'), index=False)
        fa = {a for a, _ in fires}
        new = []
        for m, s in zip(sub.molecule_id.astype(str), sub.smiles):
            if m in fa:
                x = s.split(';'); x[0], x[1] = x[1], x[0]; s = ';'.join(x)
            new.append(s)
        res = sub.assign(smiles=new)
        assert len(res) == len(sub)
        res.to_csv(sub_path + '.tmp', index=False); os.replace(sub_path + '.tmp', sub_path)
    return [a for a, _ in fires]


if NET_ON:
    try:
        _net_run()
    except Exception:
        import traceback
        traceback.print_exc()
        if not (bool(__import__('os').getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
            raise
