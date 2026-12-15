"""FRIGID offline test, step 1: molecules + positive spectra + leak flags.
fiora_venv python -I -X utf8 analysis/frigid/prep.py [--n-panel 60 --n-hb 60]
Out: work/frigid/mols.parquet, work/frigid/spectra.parquet, work/frigid/leak.json"""
import argparse, json, sys
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

ROOT = 'C:/Users/adity/Downloads/Enveda'
OUT = f'{ROOT}/work/frigid'
sys.path.insert(0, f'{ROOT}/analysis/extlib')
from keys import _key  # noqa: E402  (competition match key: tautomer-canonical InChIKey14)

RDLogger.DisableLog('rdApp.*')
POS = {'[M+H]+', '[M+Na]+', '[M+K]+', '[M+NH4]+', '[M-H2O+H]+', '[M]+'}


def molrow(sset, mid, smi):
    m = Chem.MolFromSmiles(smi)
    return dict(set=sset, mid=mid, smiles=smi, key=_key(smi), ik14=Chem.MolToInchiKey(m)[:14],
                formula=CalcMolFormula(m), heavy=m.GetNumHeavyAtoms())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n-panel', type=int, default=60); ap.add_argument('--n-hb', type=int, default=60)
    a = ap.parse_args()
    rng = np.random.RandomState(0)
    # (a) Enveda NP examples (timsTOF), as analysis/graft/panel_test.py loads them
    T = ds.dataset(f'{ROOT}/data/train.parquet').to_table(
        filter=ds.field('ingest_lib') == 'enveda-np-examples',
        columns=['inchikey14', 'normalized_smiles', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']).to_pandas()
    T = T[T.adduct.isin(POS)]
    mols, spec = [], []
    for k, g in T.groupby('inchikey14'):
        mols.append(molrow('panel', 'p:' + k, g.normalized_smiles.iloc[0]))
        for r in g.itertuples():
            spec.append(dict(mid='p:' + k, adduct=r.adduct, prec=r.precursor_mz, mz=np.asarray(r.ms2_mzs, float),
                             it=np.asarray(r.ms2_normalized_intensities, float)))
    # (b) hardbench NP stratum, MassSpecGym-train-free
    msg = pd.read_csv(f'{ROOT}/ext/massspecgym/MassSpecGym.tsv', sep='\t', usecols=['inchikey', 'smiles', 'fold'])
    msg['ik14'] = msg.inchikey.str[:14]
    msg_fold = msg.groupby('ik14').fold.agg(lambda f: ','.join(sorted(set(f))))
    H = pd.read_parquet(f'{ROOT}/work/hardbench/bench_hard_mols.parquet')
    H = H[H.stratum == 'np']
    S = pd.read_parquet(f'{ROOT}/work/hardbench/bench_hard_spectra.parquet')
    S = S[S.adduct.isin(POS)]
    H = H[H.mid.isin(set(S.mid))]
    hb = [molrow('hb', r.mid, r.truth_smiles_train) for r in H.itertuples()]
    hb = [m for m in hb if 'train' not in msg_fold.get(m['ik14'], '')]
    M =pd.DataFrame(mols + hb)
    excl = set(pd.read_csv(f'{ROOT}/work/frigid/dl/FRIGID/data/exclude_inchikeys.csv').inchi.str[:14])
    M['msg_folds'] = M.ik14.map(msg_fold).fillna('')
    M['dlm_excluded'] = M.ik14.isin(excl)
    leak = {s: dict(n=int((M.set == s).sum()), msg_train=int(M[M.set == s].msg_folds.str.contains('train').sum()),
                    msg_any=int((M[M.set == s].msg_folds != '').sum()), dlm_excluded=int(M[M.set == s].dlm_excluded.sum()))
            for s in ('panel', 'hb')}
    M.to_parquet(f'{OUT}/mols_all.parquet', index=False)
    keep = []
    for s, n in (('panel', a.n_panel), ('hb', a.n_hb)):
        sub = M[M.set == s]
        keep.append(sub.iloc[rng.permutation(len(sub))[:n]])
    M = pd.concat(keep, ignore_index=True)
    hs = S[S.mid.isin(set(M.mid))]
    spec += [dict(mid=r.mid, adduct=r.adduct, prec=r.prec, mz=np.asarray(r.mz, float), it=np.asarray(r.it, float))
             for r in hs.itertuples()]
    SP = pd.DataFrame(spec); SP = SP[SP.mid.isin(set(M.mid))]
    M.to_parquet(f'{OUT}/mols.parquet', index=False); SP.to_parquet(f'{OUT}/spectra.parquet', index=False)
    leak['sample'] = M.groupby('set').size().to_dict()
    json.dump(leak, open(f'{OUT}/leak.json', 'w'), indent=1)
    print(json.dumps(leak), len(SP), 'spectra')


if __name__ == '__main__':
    main()
