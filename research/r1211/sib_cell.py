# ===== SIB: Enveda-sibling swap (research helper 12-10, analysis/deepseek/an_sib3.py) =====
# Put this cell LAST (after cell 41, the c2 / R* swap). Rank 2 takes rank 1 when rank 2 is a near-twin of one of the
# 250 enveda-np-examples structures and rank 1 is not: Morgan r2/2048 max Tanimoto s2 >= SIB_THR and s2 > s1 + SIB_GAP,
# library_max < 0.825 only. It gates itself: if the hidden molecules have no example twins, nothing fires (= a tie).
# Bench (195 v69 lists, after r2b, leave-one-out, exact twins removed): 7 fires, 7 rescues, 0 breaks, +3.5 units,
# jitter p95 +1.5, both halves positive. Any error: submission.csv stays as it is.
SIB_ON, SIB_THR, SIB_GAP, SIB_CAP, SIB_LIB = True, 0.7, 0.2, 30, 0.825


def _sib_run(work='/kaggle/working'):
    import os
    import pandas as pd
    import pyarrow.parquet as pq
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    comp = str(globals().get('COMP', '/kaggle/input/enveda-casmi-26-molecule-identification-from-mass-spectra'))
    ex = pq.read_table(os.path.join(comp, 'train.parquet'), columns=['ingest_lib', 'inchikey14', 'normalized_smiles'],
                       filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas().drop_duplicates('inchikey14')
    ms = [Chem.MolFromSmiles(s) for s in ex.normalized_smiles]
    ref = [gen.GetFingerprint(m) for m in ms if m is not None]
    assert len(ref) >= 200, f'only {len(ref)} example structures'

    def sib(smi):
        m = Chem.MolFromSmiles(smi)
        return max(DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(m), ref)) if m is not None else 0.0

    lm = (pd.read_parquet(os.path.join(work, 'frozen_candidate_evidence.parquet'), columns=['molecule_id', 'library_max'])
          .groupby('molecule_id').library_max.max().to_dict())
    sub_path = os.path.join(work, 'submission.csv')
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    fires = []
    for i, (mid, x) in enumerate(zip(sub.molecule_id, sub.smiles)):
        L = x.split(';')
        if len(L) < 2 or lm.get(mid, 0.0) >= SIB_LIB:
            continue
        s1, s2 = sib(L[0]), sib(L[1])
        if s2 >= SIB_THR and s2 > s1 + SIB_GAP:
            fires.append((s2 - s1, i, s1, s2))
    fires = sorted(fires, reverse=True)[:SIB_CAP]
    new = list(sub.smiles)
    for _, i, s1, s2 in fires:
        L = new[i].split(';'); L[0], L[1] = L[1], L[0]; new[i] = ';'.join(L)
    print(f'[sib] fired {len(fires)} of {len(sub)}', [(sub.molecule_id[i], round(a, 2), round(b, 2)) for _, i, a, b in fires], flush=True)
    if fires:
        sub.to_csv(os.path.join(work, 'submission_pre_sib.csv'), index=False)
        res = sub.assign(smiles=new)
        assert len(res) == len(sub) and all(a.split(';')[0] == b.split(';')[1] for a, b, f in
                                            zip(sub.smiles, res.smiles, [i in {j for _, j, _, _ in fires} for i in range(len(sub))]) if f)
        res.to_csv(sub_path + '.tmp', index=False); os.replace(sub_path + '.tmp', sub_path)


if SIB_ON:
    try:
        _sib_run()
    except Exception:
        import traceback
        traceback.print_exc()
        if not (bool(__import__('os').getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))):
            raise
