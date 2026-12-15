# ===== ours (p531nl): demote a rank-1 leader that is in no structure database =====
# web1208 T8: on 234 simulated NP lists, 18 leaders were in neither the train set nor COCONUT (the 710k v2 pool):
# all 18 were wrong. Rule: if the leader is not in the v2 pool, no library match >= 0.825, and the leader is not a
# VT insert (same rank 1 as submission_before_vt.csv), the best-ranked same-formula COCONUT member moves to rank 1, old
# leader to rank 2 (sim: 16 fires, 10 rescued, 0 right leaders lost, +0.025). Any error -> unchanged. nl_audit.json.
NL_ON = True
NL_LIB_GUARD = 0.825


def _nl_run(work, g):
    import json, os, traceback
    from pathlib import Path
    import pandas as pd
    from rdkit import Chem
    work = Path(work)
    audit = dict(rerun=bool(g.get('IS_RERUN')), lib_guard=NL_LIB_GUARD)
    try:
        if not NL_ON:
            raise RuntimeError('NL_ON False')
        sub = pd.read_csv(work / 'submission.csv', dtype=str, keep_default_na=False)
        pm = sorted(Path(g.get('NL_POOL_ROOT', '/kaggle/input')).rglob('pool_meta.parquet'), key=lambda q: len(str(q)))
        pm = [q for q in pm if q.parent.name.endswith('casmi26-v2-pool')]
        pool = pd.read_parquet(pm[0], columns=['key', 'src'])
        allk, coco = set(pool.key), set(pool.key[pool.src >= 2])
        formula, key = g['_c2_chem']()
        lib = g['_c2_libmax'](str(work), g)
        bv = work / 'submission_before_vt.csv'
        ref = dict(pd.read_csv(bv, dtype=str, keep_default_na=False).iloc[:, :2].values) if bv.exists() else {}

        def ks(s):   # plain InChIKey-14 and the metric's tautomer key (the pool mostly holds plain keys)
            m = Chem.MolFromSmiles(s) if s else None
            return {Chem.MolToInchiKey(m)[:14], key(s)} - {None, ''} if m is not None else set()
        changes, fired, n = {}, [], dict(lists=0, lib=0, vt=0, in_pool=0, no_coco=0)
        for m, x in zip(sub.molecule_id, sub.smiles):
            L = [t for t in x.split(';') if t]
            if len(L) < 2:
                continue
            n['lists'] += 1
            if lib.get(str(m), 0.0) >= NL_LIB_GUARD:
                n['lib'] += 1; continue
            r0 = ref.get(m, '').split(';')[0]
            if r0 and key(r0) != key(L[0]):
                n['vt'] += 1; continue
            if ks(L[0]) & allk:
                n['in_pool'] += 1; continue
            f0 = formula(L[0])   # sim: same formula keeps 10 of 11 rescues and stops cross-formula jumps
            j = next((i for i in range(1, len(L)) if formula(L[i]) == f0 and ks(L[i]) & coco), None)
            if j is None:
                n['no_coco'] += 1; continue
            changes[m] = [L[j], L[0]] + [t for i, t in enumerate(L[1:], 1) if i != j]
            fired.append(dict(mid=m, old=L[0], new=L[j], from_rank=j + 1))
        audit.update(n, pool_rows=len(pool), ref_rows=len(ref), n_fired=len(fired), fired=fired[:80], reason=None)
        if changes:
            out = sub.assign(smiles=[';'.join(changes[m]) if m in changes else x for m, x in zip(sub.molecule_id, sub.smiles)])
            assert list(out.molecule_id) == list(sub.molecule_id)
            assert all(len(changes[m]) == len([t for t in x.split(';') if t]) for m, x in zip(sub.molecule_id, sub.smiles) if m in changes)
            (work / 'submission_before_nl.csv').write_text((work / 'submission.csv').read_text())
            out.to_csv(work / 'submission.csv', index=False)
    except Exception:
        audit['reason'] = traceback.format_exc()[-1500:]
    (work / 'nl_audit.json').write_text(json.dumps(audit, indent=1, default=str))
    print('[nl]', {k: v for k, v in audit.items() if k != 'fired'}, flush=True)
    return audit


_nl_run('/kaggle/working', globals())
