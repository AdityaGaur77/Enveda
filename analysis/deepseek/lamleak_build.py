"""LAMLEAK step 1: build the p514_bench5 molecule set and tag every structure with its MSG status.

Mirrors analysis/deepseek/p514_bench2.build() exactly (same rows, same order, same truth index) and adds
truth_smi + InChIKey-14 for the truth and for every candidate.

Writes analysis/deepseek/work/lamleak/bench.json
"""
import json
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog('rdApp.*')
ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
OUT = ROOT / 'analysis/deepseek/work/lamleak'
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / 'ext' / 'ahmedberatozer__casmi26-glacier'))


def k14(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return None
    try:
        return Chem.MolToInchiKey(m)[:14]
    except Exception:
        return None


def build(topn):
    df = pd.read_parquet(ROOT / 'work/isobench/features.parquet')
    extra = json.loads((ROOT / 'work/isobench/scores_glacier_all.json').read_text())
    for k, d in extra.items():
        df[k] = [d.get(a, {}).get(b) for a, b in zip(df.mid, df.smiles)]
        df[k] = pd.to_numeric(df[k], errors='coerce')
    df = df[df['pop'].notna()]
    cols = ['pop', 'glacier', 'glacier_stock', 'glacier_ft2', 'glacier_ft2_all', 'glacier_mix', 'metfrag']
    mols = []
    for mid, g in df.groupby('mid', sort=False):
        if int(g.truth.sum()) < 1:
            continue
        g = g.sort_values('pop', ascending=False, kind='stable')
        n = min(topn, len(g))
        smis = list(g.smiles)[:n]
        fms = []
        for s in smis:
            m = Chem.MolFromSmiles(s)
            fms.append(rdMolDescriptors.CalcMolFormula(m) if m is not None else '<bad>')
        t = int(g.truth.values.argmax())
        mols.append(dict(mid=mid, smis=smis, fms=fms, truth=t,
                         truth_smi=str(g.smiles.values[t]),
                         sc={c: dict(zip(g.smiles, [None if pd.isna(v) else float(v) for v in g[c]])) for c in cols}))
    return mols


def main():
    msg = pd.read_csv(ROOT / 'ext/massspecgym/MassSpecGym.tsv', sep='\t',
                      usecols=['inchikey', 'fold'], low_memory=False)
    msg['k14'] = msg.inchikey.astype(str).str[:14]
    all_keys = set(msg.k14)
    fold_of = {}
    for k, f in zip(msg.k14, msg.fold):
        fold_of.setdefault(k, set()).add(f)
    train_keys = {k for k, f in fold_of.items() if 'train' in f}
    print(f'MSG: {len(all_keys)} unique keys, {len(train_keys)} in train')

    mols = build(25)
    print('bench molecules', len(mols))

    uniq = {}
    for m in mols:
        uniq[m['truth_smi']] = None
        for s in m['smis']:
            uniq[s] = None
    print('unique structures to key', len(uniq))
    for i, s in enumerate(list(uniq)):
        uniq[s] = k14(s)
        if i % 5000 == 0:
            print('  keyed', i, flush=True)

    for m in mols:
        m['truth_k14'] = uniq.get(m['truth_smi'])
        m['cand_k14'] = [uniq.get(s) for s in m['smis']]
        tk = m['truth_k14']
        m['truth_in_msg'] = bool(tk and tk in all_keys)
        m['truth_folds'] = sorted(fold_of.get(tk, [])) if tk else []
        m['truth_in_msg_train'] = bool(tk and tk in train_keys)
        rivals = [k for i, k in enumerate(m['cand_k14']) if i != m['truth'] and k]
        m['n_rivals'] = len(rivals)
        m['n_rivals_msg'] = sum(1 for k in rivals if k in all_keys)
        m['n_rivals_msg_train'] = sum(1 for k in rivals if k in train_keys)
        # truth outside the 25-window
        m['truth_in_window'] = m['truth'] < len(m['smis'])

    (OUT / 'bench.json').write_text(json.dumps(mols), encoding='utf-8')

    n = len(mols)
    in_msg = [m for m in mols if m['truth_in_msg']]
    in_train = [m for m in mols if m['truth_in_msg_train']]
    print(f'\nbench {n} molecules')
    print(f'  truth in MSG (any fold): {len(in_msg)}  ({100*len(in_msg)/n:.1f}%)')
    print(f'  truth in MSG train     : {len(in_train)}  ({100*len(in_train)/n:.1f}%)')
    from collections import Counter
    foldc = Counter('+'.join(m['truth_folds']) or 'none' for m in mols)
    print('  truth fold combos:', dict(foldc))
    print('  truth key resolution failures:', sum(1 for m in mols if not m['truth_k14']))
    print('  truth outside top-25 window:', sum(1 for m in mols if not m['truth_in_window']))
    tr = sum(m['n_rivals'] for m in mols)
    trm = sum(m['n_rivals_msg'] for m in mols)
    trmt = sum(m['n_rivals_msg_train'] for m in mols)
    print(f'  rivals total {tr}: in MSG {trm} ({100*trm/max(tr,1):.1f}%), in MSG train {trmt} ({100*trmt/max(tr,1):.1f}%)')
    pure = [m for m in mols if m['n_rivals_msg'] == 0]
    print(f'  molecules whose every rival is outside MSG: {len(pure)}')
    print('wrote', OUT / 'bench.json')


if __name__ == '__main__':
    main()
