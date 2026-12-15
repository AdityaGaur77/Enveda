"""Build the private dataset for the MIST fine-tune notebook (kaggle/mist_ft) -> work/mist_ft_ds/.
work/frigid/venv/Scripts/python.exe -I -X utf8 analysis/mist_ft/prep.py [--procs 12] [--limit-rg 0]
Holdout (excluded from training, by InChIKey14 OR tautomer-canonical key = competition key):
  sanpier 10% validation structures, every hardbench molecule, the enveda-np-examples (250 panel) molecules.
Out:
  mist_init.pt          ScaledMIST msg_aug EMA weights + model config (plain tensors/dicts, torch weights_only safe)
  mist_scaled/          ScaledMIST model code (FRIGID src/mist/models/scaled, MIT) + feat.py
  excluded_ik14.txt     holdout InChIKey14 list (the notebook asserts no training row is in it)
  mist_ft_data.npz      featurised positive-mode spectra (split 0 train, 1 val timsTOF, 2 val panel) + packed 4096 fps
  dataset-metadata.json"""
import argparse, json, os, pickle, shutil, sys, time
from multiprocessing import Pool
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = 'C:/Users/adity/Downloads/Enveda'
OUT = f'{ROOT}/work/mist_ft_ds'
CACHE = f'{ROOT}/work/mist_ft_cache'
TRAIN = f'{ROOT}/data/train.parquet'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feat as F  # noqa: E402
POS = list(F.ADDUCT)
_S = {}


def _init():
    from rdkit import RDLogger
    from rdkit.Chem import RDConfig, rdFingerprintGenerator
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    sys.path.append(os.path.join(RDConfig.RDContribDir, 'NP_Score'))
    import npscorer
    _S.update(np=npscorer, npm=npscorer.readNPModel(), taut=rdMolStandardize.TautomerEnumerator(),
              gen=rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096))


def _mol(smi):
    """smiles -> (tautomer key, packed Morgan r2 4096 fp, NP-likeness)."""
    from rdkit import Chem
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None, None, np.nan
    try:
        tk = Chem.MolToInchiKey(_S['taut'].Canonicalize(m))[:14]
    except Exception:
        tk = None
    try:
        nps = float(_S['np'].scoreMol(m, _S['npm']))
    except Exception:
        nps = np.nan
    return tk, np.packbits(_S['gen'].GetFingerprintAsNumPy(m).astype(np.uint8), bitorder='little'), nps


def _rg(i):
    """Featurise the positive-mode spectra of one parquet row group."""
    t = pq.ParquetFile(TRAIN).read_row_group(i, columns=['ingest_lib', 'inchikey14', 'molecular_formula', 'instrument_type',
                                                         'adduct', 'ms2_mzs', 'ms2_normalized_intensities']).to_pandas()
    t = t[t.adduct.isin(POS)]
    keep, forms, ints, ions, lens = [], [], [], [], []
    for j, r in enumerate(t.itertuples()):
        f = F.featurize(r.molecular_formula, r.adduct, r.ms2_mzs, r.ms2_normalized_intensities)
        if f is None:
            continue
        keep.append(j); forms.append(f[0]); ints.append(f[1]); ions.append(f[2]); lens.append(len(f[0]))
    s = t.iloc[keep]
    out = dict(ik14=s.inchikey14.values, lib=s.ingest_lib.values, tims=(s.instrument_type == 'timsTOF').values,
                ion=np.array(ions, np.int8), lens=np.array(lens, np.int64), n_pos=len(t),
                form=np.vstack(forms) if forms else np.zeros((0, 18), np.uint8),
                inten=np.concatenate(ints).astype(np.float16) if ints else np.zeros(0, np.float16))
    pickle.dump(out, open(f'{CACHE}/rg{i}.tmp', 'wb')); os.replace(f'{CACHE}/rg{i}.tmp', f'{CACHE}/rg{i}.pkl')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--procs', type=int, default=12); ap.add_argument('--limit-rg', type=int, default=0)
    ap.add_argument('--n-val-mols', type=int, default=1500); ap.add_argument('--val-spec-per-mol', type=int, default=3)
    a = ap.parse_args()
    t0 = time.time(); rng = np.random.default_rng(0)
    os.makedirs(OUT, exist_ok=True); os.makedirs(CACHE, exist_ok=True)
    from rdkit import Chem
    pt = Chem.GetPeriodicTable()
    assert np.allclose(F.MASS, [pt.GetMostCommonIsotopeMass(e) for e in F.EL], atol=1e-6)

    # ---- holdout molecules
    SPM = pd.read_parquet(f'{ROOT}/ext/sanpier__casmi-spectrum-model-v1/molecules.parquet', columns=['key', 'smiles', 'split'])
    SPV = SPM[SPM.split == 'validation']
    HB = pd.read_parquet(f'{ROOT}/work/hardbench/bench_hard_mols.parquet', columns=['key', 'sanpier_key', 'truth_smiles_train'])
    T = pd.read_parquet(TRAIN, columns=['ingest_lib', 'inchikey14', 'normalized_smiles', 'adduct'])
    PAN = T[T.ingest_lib == 'enveda-np-examples'].drop_duplicates('inchikey14')
    hb_keys = set(HB.key) | set(HB.sanpier_key); pan_keys = set(PAN.inchikey14)
    ex_smiles = list(SPV.smiles) + list(HB.truth_smiles_train) + list(PAN.normalized_smiles)
    ex_ik = set(SPV.key) | hb_keys | pan_keys
    for s in ex_smiles:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            ex_ik.add(Chem.MolToInchiKey(m)[:14])
    print(f'[hold] sanpier val {len(SPV)} hb {len(HB)} panel {len(PAN)} -> {len(ex_ik)} ik14 ({time.time() - t0:.0f}s)', flush=True)

    # ---- molecules with positive spectra: tautomer key, fingerprint, NP score
    M = T[T.adduct.isin(POS)].drop_duplicates('inchikey14')[['inchikey14', 'normalized_smiles']].reset_index(drop=True)
    del T
    cache = f'{CACHE}/mols.pkl'  # stage cache: a killed run resumes here
    if os.path.exists(cache):
        ex_tk, R = pickle.load(open(cache, 'rb'))
    else:
        with Pool(a.procs, initializer=_init) as p:
            ex_tk = set(k for k, _, _ in p.map(_mol, ex_smiles, chunksize=200)) - {None}
            R = p.map(_mol, M.normalized_smiles.tolist(), chunksize=200)
        pickle.dump((ex_tk, R), open(cache, 'wb'))
    M['tk'] = [r[0] for r in R]; M['np'] = [r[2] for r in R]
    ok = np.array([r[1] is not None for r in R])
    FP = np.zeros((len(M), 512), np.uint8); FP[ok] = np.vstack([r[1] for r in R if r[1] is not None])
    M['ok'] = ok
    M['ex'] = M.inchikey14.isin(ex_ik) | M.tk.isin(ex_tk)
    ex_ik |= set(M.inchikey14[M.ex])  # tautomer-matched train ik14s join the list the notebook asserts against
    open(f'{OUT}/excluded_ik14.txt', 'w').write('\n'.join(sorted(ex_ik)) + '\n')
    print(f'[mols] {len(M)} positive-mode mols, excluded {int(M.ex.sum())} (by tautomer only '
          f'{int((M.ex & ~M.inchikey14.isin(set(SPV.key) | hb_keys | pan_keys)).sum())}), no-rdkit {int((~ok).sum())} '
          f'({time.time() - t0:.0f}s)', flush=True)

    # ---- spectra
    nrg = pq.ParquetFile(TRAIN).num_row_groups
    rgs = list(range(nrg if not a.limit_rg else a.limit_rg))
    todo = [i for i in rgs if not os.path.exists(f'{CACHE}/rg{i}.pkl')]
    if todo:
        with Pool(min(a.procs, 8)) as p:  # row groups are big; fewer procs keeps RAM in check
            p.map(_rg, todo, chunksize=1)
    parts = [pickle.load(open(f'{CACHE}/rg{i}.pkl', 'rb')) for i in rgs]
    n_pos = sum(q['n_pos'] for q in parts)
    S = pd.DataFrame(dict(ik14=np.concatenate([q['ik14'] for q in parts]), lib=np.concatenate([q['lib'] for q in parts]),
                          tims=np.concatenate([q['tims'] for q in parts]), ion=np.concatenate([q['ion'] for q in parts]),
                          lens=np.concatenate([q['lens'] for q in parts])))
    form = np.vstack([q['form'] for q in parts]); inten = np.concatenate([q['inten'] for q in parts]); del parts
    S['row0'] = np.concatenate([[0], np.cumsum(S.lens.values)[:-1]])
    print(f'[spec] positive {n_pos}, featurised {len(S)} ({len(S) / max(n_pos, 1):.1%}), rows {len(form)} '
          f'({time.time() - t0:.0f}s)', flush=True)
    Mi = M.set_index('inchikey14')
    S = S[S.ik14.isin(Mi.index[Mi.ok])]
    ex = S.ik14.map(Mi.ex).values
    split = np.full(len(S), -1, np.int8); split[~ex] = 0
    split[S.ik14.isin(pan_keys).values] = 2
    cand = S[ex & S.tims.values & S.ik14.isin(set(SPV.key)).values & ~S.ik14.isin(hb_keys | pan_keys).values]
    vm = rng.permutation(cand.ik14.unique())[:a.n_val_mols]
    vi = cand[cand.ik14.isin(vm)].groupby('ik14').head(a.val_spec_per_mol).index
    split[S.index.get_indexer(vi)] = 1
    S['split'] = split; S = S[S.split >= 0].reset_index(drop=True)
    assert not S[S.split == 0].ik14.isin(ex_ik).any()

    # ---- pack
    mols = pd.Index(S.ik14.unique())
    sel = np.concatenate([np.arange(r, r + n) for r, n in zip(S.row0.values, S.lens.values)])
    libs = sorted(S.lib.unique())
    nspec = S.groupby('ik14').size()
    np.savez_compressed(
        f'{OUT}/mist_ft_data.npz', form=form[sel], inten=inten[sel],
        off=np.concatenate([[0], np.cumsum(S.lens.values)]).astype(np.int64), ion=S.ion.values.astype(np.int8),
        mol=mols.get_indexer(S.ik14).astype(np.int32), split=S.split.values, tims=S.tims.values,
        lib=S.lib.map({l: i for i, l in enumerate(libs)}).values.astype(np.int8), lib_names=np.array(libs),
        ik14=mols.values.astype('<U14'), fp=FP[Mi.index.get_indexer(mols)], np_score=Mi.np.reindex(mols).values.astype(np.float16),
        nspec=nspec.reindex(mols).values.astype(np.int32))
    rep = dict(n_mols=len(mols), libs=libs, sec=round(time.time() - t0),
               by_split={int(k): dict(spectra=int(v), mols=int(S[S.split == k].ik14.nunique())) for k, v in S.split.value_counts().items()},
               train_tims=int(S[S.split == 0].tims.sum()), train_np_mols=int((Mi.np.reindex(S[S.split == 0].ik14.unique()) > 0).sum()),
               mean_rows=float(S.lens.mean()), excluded_ik14=len(ex_ik))
    json.dump(rep, open(f'{OUT}/prep_report.json', 'w'), indent=1)
    print(json.dumps(rep, indent=1), flush=True)

    # ---- model weights + code
    sys.path.insert(0, f'{ROOT}/analysis/frigid')
    import run_frigid as R
    import torch
    ck = R.safe_load(f'{ROOT}/work/frigid/dl/mist_msg_aug.ckpt')
    torch.save(dict(state_dict=ck['ema_model'], config=R.unstub(ck['config'])['model'], source='mist_msg_aug.ckpt (MIT) EMA'),
               f'{OUT}/mist_init.pt')
    src = f'{ROOT}/work/frigid/dl/FRIGID/src/mist/models/scaled'
    shutil.copytree(src, f'{OUT}/mist_scaled', ignore=shutil.ignore_patterns('__pycache__'), dirs_exist_ok=True)
    shutil.copyfile(f'{ROOT}/analysis/mist_ft/feat.py', f'{OUT}/mist_scaled/feat.py')
    json.dump({'title': 'casmi26-mist-ft-assets', 'id': 'ditygr/casmi26-mist-ft-assets', 'licenses': [{'name': 'other'}]},
              open(f'{OUT}/dataset-metadata.json', 'w'), indent=1)
    print('done', round(time.time() - t0), 's', flush=True)


if __name__ == '__main__':
    main()
