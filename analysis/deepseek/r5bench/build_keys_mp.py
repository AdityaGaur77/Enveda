"""Parallel build of the tautomer-canonical InChIKey14 cache (multiprocessing over missing smiles).
Also prints whether PLAIN InChIKey14[:14] matches the neural-score file's keys (lookup shortcut check)."""
import json
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r5bench_base as B

_dict_cache = None


def _load():
    global _dict_cache
    if _dict_cache is None:
        _dict_cache = json.load(open(B._KEY_CACHE, encoding='utf-8')) if os.path.isfile(B._KEY_CACHE) else {'f': {}, 'k': {}}
    return _dict_cache


def _work(smis):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    te = rdMolStandardize.TautomerEnumerator()
    out = {}
    for s in smis:
        try:
            m = Chem.MolFromSmiles(s) if s else None
            k = Chem.MolToInchiKey(te.Canonicalize(m))[:14] if m is not None else None
            out[s] = k or None
        except Exception:
            out[s] = None
    return out


def main():
    bench = B.load_bench()
    need = set()
    for m in bench:
        for c in m['cands']:
            need.add(c['smiles'])
    import pandas as pd
    try:
        meta = pd.read_parquet(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'judge_meta.parquet'))
        need |= set(meta.smiles.astype(str))
    except Exception:
        pass
    d = _load()
    todo = sorted(need - set(d['k']))
    print(f'total {len(need)} | cached {len(d["k"])} | todo {len(todo)}', flush=True)
    if todo:
        CH = 200
        chunks = [todo[i:i + CH] for i in range(0, len(todo), CH)]
        with Pool(processes=8) as pool:
            for i, res in enumerate(pool.imap_unordered(_work, chunks)):
                d['k'].update(res)
                if (i + 1) % 10 == 0:
                    json.dump(d, open(B._KEY_CACHE, 'w', encoding='utf-8'))
                    print(f'{len(d["k"])}/{len(need)} cached', flush=True)
        json.dump(d, open(B._KEY_CACHE, 'w', encoding='utf-8'))
    print(f'DONE {len(d["k"])}', flush=True)

    # plain-key vs sc-file key agreement on the first molecule's candidates
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    sc, _, _ = B.load_signals()
    m0 = bench[0]
    sc_keys = set((sc.get(m0['mid']) or {}).keys())
    plain = {Chem.MolToInchiKey(Chem.MolFromSmiles(c['smiles']))[:14] for c in m0['cands'] if Chem.MolFromSmiles(c['smiles'])}
    print('sc keys:', len(sc_keys), '| plain keys:', len(plain), '| overlap:', len(sc_keys & plain), flush=True)
    match = sum(1 for c in m0['cands'] if (sc.get(m0['mid']) or {}).get(d['k'].get(c['smiles'])) is not None)
    print('candidates resolvable via tautomer-cache key:', match, '/', len(m0['cands']), flush=True)


if __name__ == '__main__':
    main()
