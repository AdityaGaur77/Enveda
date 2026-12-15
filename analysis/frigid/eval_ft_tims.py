"""FRIGID on held-out TIMSTOF molecules (the hidden test's instrument), base MIST vs the fine-tuned MIST.
eval_ft.py uses hardbench molecules (Orbitrap/QTOF), where the fine-tune gave no gain; the fine-tune's own timsTOF
validation went 0.36 -> 0.67 Tanimoto, so this is the fair test.
work/frigid/venv/Scripts/python.exe -I -X utf8 analysis/frigid/eval_ft_tims.py --n-eval 25
Out: work/frigid/eval_tims{a.tag}.json, work/frigid/gen_tims_<base|ft>.jsonl (resumable)."""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd
from rdkit import Chem

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_ft as E  # noqa: E402  (load, predict, tani, GEN, R, F, _key)

ROOT, W = E.ROOT, E.W
ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', default=f'{ROOT}/work/mist_ft_out/mist_ft_best.pt')
ap.add_argument('--n-eval', type=int, default=25); ap.add_argument('--n-tune', type=int, default=100)
ap.add_argument('--max-heavy', type=int, default=30); ap.add_argument('--lib', default=''); ap.add_argument('--tag', default=''); ap.add_argument('--only', default='')
ap.add_argument('--n-samples', type=int, default=64)
a = ap.parse_args()
E.torch.set_num_threads(16); np.random.seed(0)

excl = set(open(f'{ROOT}/work/mist_ft_ds/excluded_ik14.txt').read().split())
cols = ['ingest_lib', 'instrument_type', 'inchikey14', 'normalized_smiles', 'molecular_formula', 'adduct',
        'ms2_mzs', 'ms2_normalized_intensities']
T = pd.read_parquet(f'{ROOT}/data/train.parquet', columns=cols)
T = T[(T.instrument_type == 'timsTOF') & T.inchikey14.isin(excl) & T.adduct.isin(set(E.F.ADDUCT))]
if a.lib: T = T[T.ingest_lib == a.lib]
mols = T.drop_duplicates('inchikey14')[['inchikey14', 'normalized_smiles', 'molecular_formula', 'ingest_lib']].copy()
mols['heavy'] = [Chem.MolFromSmiles(s).GetNumHeavyAtoms() if Chem.MolFromSmiles(s) else 999 for s in mols.normalized_smiles]
mols = mols[mols.heavy <= a.max_heavy].sample(frac=1.0, random_state=0)
a.n_tune = min(a.n_tune, len(mols) - a.n_eval); assert a.n_tune >= 20, len(mols)
ev, tu = mols.iloc[:a.n_eval], mols.iloc[a.n_eval:a.n_eval + a.n_tune]
print('timsTOF held-out mols <=', a.max_heavy, 'heavy atoms:', len(mols), '| libs', ev.ingest_lib.value_counts().to_dict(), flush=True)
S = T.rename(columns={'ms2_mzs': 'mz', 'ms2_normalized_intensities': 'it'})
Sg = {k: g.head(8) for k, g in S[S.inchikey14.isin(set(ev.inchikey14) | set(tu.inchikey14))].groupby('inchikey14')}
truth = {r.inchikey14: E.GEN.GetFingerprintAsNumPy(Chem.MolFromSmiles(r.normalized_smiles)).astype(bool)
         for r in pd.concat([ev, tu]).itertuples()}
dlm = E.R.load_dlm(f'{W}/dl/frigid_pretrained_checkpoints/DLM.ckpt'); sampler = E.R.make_sampler(dlm)
plen_of = E.R.fit_length_model(dlm.tokenizer, set(mols.inchikey14))
rep = {}
for name, ck in [x for x in (('base', 'base'), ('ft', a.ckpt)) if not a.only or x[0] == a.only]:
    model = E.load(ck)
    P = {}
    for r in pd.concat([ev, tu]).itertuples():
        p = E.predict(model, r.molecular_formula, list(Sg[r.inchikey14].itertuples()), 20 if name == 'ft' else 10)
        if p is not None: P[r.inchikey14] = p
    grid = np.round(np.arange(0.05, 0.96, 0.025), 3)
    tk = [k for k in tu.inchikey14 if k in P]; ek = [k for k in ev.inchikey14 if k in P]
    thr = float(max(grid, key=lambda t: np.mean([E.tani(P[k] >= t, truth[k]) for k in tk])))
    out = f'{W}/gen_tims{a.tag}_{name}.jsonl'
    done = {json.loads(l)['ik14']: json.loads(l) for l in open(out, encoding='utf8')} if os.path.exists(out) else {}
    with open(out, 'a', encoding='utf8') as fo:
        for k in ek:
            if k in done: continue
            r = ev.set_index('inchikey14').loc[k]; t1 = time.time(); fb = (P[k] >= thr).astype(np.float32)
            preds, gen, nv = E.R.generate(sampler, fb, r.molecular_formula, plen_of(r.molecular_formula), a.n_samples, 32, 1.0, 10.0)
            rec = dict(ik14=k, fp_vs_truth=E.tani(fb > 0, truth[k]), sec=round(time.time() - t1, 1), preds=preds[:25])
            fo.write(json.dumps(rec) + '\n'); fo.flush(); done[k] = rec
            print(name, k, 'fp~truth %.2f' % rec['fp_vs_truth'], rec['sec'], 's', flush=True)
    ranks = []
    for k in ek:
        tkey = E._key(ev.set_index('inchikey14').loc[k].normalized_smiles)
        keys = [E._key(p[0]) for p in done[k]['preds']]
        ranks.append(keys.index(tkey) + 1 if tkey in keys else 99)
    ranks = np.array(ranks)
    rep[name] = dict(threshold=thr, n=len(ek), tanimoto=round(float(np.mean([E.tani(P[k] >= thr, truth[k]) for k in ek])), 3),
                     top1=round(float((ranks == 1).mean()), 3), top10=round(float((ranks <= 10).mean()), 3))
    print(json.dumps({name: rep[name]}), flush=True)
json.dump(rep, open(f'{W}/eval_tims{a.tag}.json', 'w'), indent=1)
