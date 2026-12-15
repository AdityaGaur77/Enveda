"""Class-3 generator reach with REALISTIC analogs (2026-10-27): parents = the top-K DreaMS spectral neighbour structures
from MassSpecGym (leave-structure-out, as analysis/dreams/bench_dreams.py) instead of the oracle nearest structure.
derive() with the gen_reach2 rule set, delta = truth mass - parent mass (the precursor mass is known at test time);
tautomer-aware match. Reports reach@K and the pooled product count per molecule.

work/fiora_venv/Scripts/python.exe analysis/class3/gen_reach_dreams.py [--k 10]
"""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'dreams'))
import gen_reach2 as R  # noqa: E402
from bench_dreams import DL, ROOT, SafeUnpickler, log  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--k', type=int, default=10); a = ap.parse_args()
    spec = importlib.util.spec_from_file_location('dreams_minimal_model', f'{DL}/dreams_minimal_model.py')
    DM = importlib.util.module_from_spec(spec); spec.loader.exec_module(DM)
    torch.set_num_threads(4)
    model = DM.load_model(f'{DL}/embedding_model_state_dict.pt', device='cpu')
    meta = SafeUnpickler(open(f'{DL}/MassSpecGym_DreaMS_meta.pkl', 'rb')).load()
    E = np.load(f'{DL}/MassSpecGym_DreaMS_embeddings.npy').astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-12
    keys, smis = np.asarray(meta['INCHIKEY']), np.asarray(meta['smiles'])
    miss = pd.read_csv(f'{ROOT}/work/class3/reach2.csv')               # 88 class-3 truths (+ oracle results)
    bench = {m['mid']: m for m in json.load(open(f'{ROOT}/work/isobench/bench.json'))}
    for k, v in R.G.EXTRA.items():
        R.G.D._TRANSFORMS[k] = v
    R.G.D._TRANSFORMS.update(R.NEW); R.G.D._COMBOS = None; R.G.D._RXN.clear()
    rows = []
    for r in miss.itertuples():
        mol = bench[r.mid]
        q = [DM.embed_spectrum(model, np.asarray(s['mz'], float), np.asarray(s['it'], float), float(s['prec']))
             for s in mol['spectra'] if s['mode'] == 'positive']
        if not q:
            rows.append(dict(mid=r.mid, lib=r.lib, oracle=r.new, first=np.nan, n=0, top_sim=np.nan)); continue
        q = np.stack([e / (np.linalg.norm(e) + 1e-12) for e in q])
        sims = np.max(E @ q.T, axis=1); sims[keys == mol['key']] = -1
        first, seen, n_all, top = np.nan, set(), 0, None
        for i in np.argsort(-sims):
            if keys[i] in seen:
                continue
            pm = Chem.MolFromSmiles(str(smis[i]))
            if pm is None:
                continue
            seen.add(keys[i]); top = sims[i] if top is None else top
            delta = mol['mass'] - ExactMolWt(pm)
            prods = R.G.D.derive(str(smis[i]), delta, tol=0.004, max_steps=2, max_per_analog=300)
            n_all += len(prods)
            got = {R.tkey(Chem.MolFromSmiles(p)) for p in prods + [str(smis[i])]}
            if np.isnan(first) and r.tk in got:
                first = len(seen)
            if len(seen) >= a.k:
                break
        rows.append(dict(mid=r.mid, lib=r.lib, oracle=r.new, first=first, n=n_all, top_sim=float(top)))
    df = pd.DataFrame(rows)
    log('class-3 truths', len(df), '| with a positive spectrum', int(df.top_sim.notna().sum()))
    for k in (1, 3, 5, a.k):
        log(f'reach@{k} (DreaMS parents) {(df["first"] <= k).mean():.0%} ({int((df["first"] <= k).sum())})')
    log(f'oracle parent reach {df.oracle.mean():.0%}; pooled products per molecule (top {a.k}) median '
        f'{df.n.median():.0f}, p90 {df.n.quantile(.9):.0f}')
    df.to_csv(f'{ROOT}/work/class3/reach_dreams.csv', index=False)


if __name__ == '__main__':
    main()
