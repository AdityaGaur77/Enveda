"""AN_GEN leak audit + overlap analysis.

1. Anchor audit: for every anchor in the warm/cold/colder neighbour parquets, verify the competition
   metric identity (f47: stereo-stripped tautomer-canonical InChIKey-14 + heavy-atom composition)
   differs from the truth's.  Any violation = leak.
2. Hit provenance: for each generated truth (warm/cold), which anchor produced it, the anchor's
   Tanimoto to the truth, the edit, and whether the shipped vote had already surfaced the truth.
3. Overlap: of the generated truths, how many were shipped-won / shipped-missed, and every arm's
   output rank on exactly those queries.
4. Cold survival: which warm hits survive with the query's own source removed (the leak-free view).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
W = ROOT / 'analysis/deepseek/work'

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')
te = rdMolStandardize.TautomerEnumerator()
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def metric_identity(smiles):
    try:
        m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
        if m is None:
            return None
        Chem.RemoveStereochemistry(m)
        key = Chem.MolToInchiKey(te.Canonicalize(m))[:14]
        counts = {}
        for atom in m.GetAtoms():
            sym = atom.GetSymbol()
            if sym != 'H':
                counts[sym] = counts.get(sym, 0) + 1
        return (key, tuple(sorted(counts.items()))) if key else None
    except Exception:
        return None


def tani(a, b):
    ma, mb = Chem.MolFromSmiles(a), Chem.MolFromSmiles(b)
    if ma is None or mb is None:
        return np.nan
    Chem.RemoveStereochemistry(ma)
    Chem.RemoveStereochemistry(mb)
    return DataStructs.TanimotoSimilarity(gen.GetFingerprint(ma), gen.GetFingerprint(mb))


pop = pd.read_parquet(W / 'big_depth_population.parquet')
ts = pd.read_csv(W / 'an_gen_truth_smiles.csv').set_index('key')['smiles'].to_dict()
truth_ids = {str(k): metric_identity(str(s)) for k, s in ts.items()}

NB = {'warm': 'analog_var_neighbors_2ad.parquet', 'cold': 'an_cold_enveda_neighbors.parquet',
      'colder': 'an_cold2_neighbors.parquet'}

print('== 1. anchor metric-identity audit ==')
for sc, f in NB.items():
    nb = pd.read_parquet(W / f)
    viol = 0
    for r in nb.itertuples(index=False):
        if metric_identity(str(r.smiles)) == truth_ids.get(str(r.key)):
            viol += 1
    print(f'  {sc:7s}: anchors {len(nb)}, metric-identity violations {viol}')

print('\n== 2+3. warm hits: provenance and arm ranks ==')
res = {}
for sc in NB:
    res[sc] = json.load(open(W / f'an_gen_{sc}.json'))
wide = {sc: pd.DataFrame(res[sc]['rows']).set_index('key') for sc in res}
reach = {sc: pd.DataFrame(res[sc]['reach']).set_index('key') if res[sc]['reach'] else pd.DataFrame()
         for sc in res}

hit_rows = []
for sc in ('warm', 'cold', 'colder'):
    rx = reach[sc]
    if not len(rx):
        continue
    hits = rx[rx.truth_generated]
    for key, r in hits.iterrows():
        w = wide[sc].loc[key]
        nb = pd.read_parquet(W / NB[sc])
        nb = nb[(nb.key.astype(str) == key) & (nb.prank == int(r.truth_gen_anchor))]
        a_smi = str(nb.smiles.iloc[0]) if len(nb) else ''
        a_cos = float(nb.modcos.iloc[0]) if len(nb) else np.nan
        hit_rows.append(dict(scenario=sc, key=key, truth_prank=r.truth_prank, edit=r.truth_edit,
                             anchor_prank=int(r.truth_gen_anchor), anchor_modcos=round(a_cos, 3),
                             tani_anchor_truth=round(tani(a_smi, ts[key]), 3),
                             shipped_rank=w.shipped_cos4, gen5_rank=w.gen5, merged5_rank=w.merged5,
                             ext5_rank=w.ext5, rank_model=w.rank_model))
hd = pd.DataFrame(hit_rows)
print(hd.to_string(index=False))

warm_keys = set(hd[hd.scenario == 'warm'].key)
cold_keys = set(hd[hd.scenario == 'cold'].key)
print('\n== 4. cold survival ==')
print(f'warm hits {len(warm_keys)}, cold hits {len(cold_keys)}, survive cold {len(warm_keys & cold_keys)}')
print('warm-only hits (depend on the query\'s own source):', sorted(warm_keys - cold_keys))

print('\n== overlap: shipped wins vs generated truths (warm) ==')
ww = wide['warm']
gen13 = hd[hd.scenario == 'warm'].set_index('key')
ship5 = ww[ww.shipped_cos4.notna() & (ww.shipped_cos4 <= 10)].index          # truth inserted by the vote
ship1 = ww[ww.shipped_cos4 == 1].index
print(f'shipped surfaces truth (output rank<=10): {len(ship5)}/100 | rank 1: {len(ship1)}')
print(f'generated truths: {len(gen13)} | of them shipped rank<=10: {len(gen13.index.intersection(ship5))}')
gm = gen13.index.difference(ship5)
print(f'generated-and-shipped-MISSED: {len(gm)} -> arm ranks on those:')
print(ww.loc[gm, ['rank_model', 'shipped_cos4', 'gen5', 'merged5', 'ext5']].to_string())
