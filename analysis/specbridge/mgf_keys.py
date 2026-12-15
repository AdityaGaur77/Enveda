"""InChIKey14 per fold from the SpecBridge training MGFs (text scan, no downloaded code).

work/fiora_venv/Scripts/python.exe -I analysis/specbridge/mgf_keys.py <mgf> [<mgf> ...] --out work/specbridge/train_keys.json
   -> {mgf name: {fold: [ik14, ...]}} plus spectrum counts per IONMODE/fold and peak-count percentiles
"""
import argparse
import json
import os
from collections import Counter, defaultdict

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mgf', nargs='+')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    res = {}
    for p in a.mgf:
        keys, modes, npk, nosmi = defaultdict(set), Counter(), [], 0
        cache = {}
        with open(p, encoding='utf8', errors='ignore') as f:
            hd, n = {}, 0
            for line in f:
                line = line.strip()
                if line == 'BEGIN IONS':
                    hd, n = {}, 0
                elif line == 'END IONS':
                    fold = (hd.get('FOLD') or 'none').lower()
                    k = None
                    for fld in ('INCHIKEY', 'INCHIAUX'):
                        v = hd.get(fld, '')
                        if len(v) >= 14 and v[:14].isalpha():
                            k = v[:14]; break
                    if k is None and hd.get('SMILES'):
                        s = hd['SMILES']
                        if s not in cache:
                            m = Chem.MolFromSmiles(s)
                            cache[s] = Chem.MolToInchiKey(m)[:14] if m is not None else None
                        k = cache[s]
                    if k is None:
                        nosmi += 1
                    else:
                        keys[fold].add(k)
                    mode = (hd.get('IONMODE') or ('negative' if hd.get('ADDUCT', '').endswith('-') else 'positive')).lower()
                    modes[f'{fold}:{mode}'] += 1
                    npk.append(n)
                elif '=' in line and not line[0].isdigit():
                    k_, v_ = line.split('=', 1); hd[k_.upper()] = v_
                elif line and line[0].isdigit():
                    n += 1
        name = os.path.basename(p)
        res[name] = {f: sorted(v) for f, v in keys.items()}
        print(name, {f: len(v) for f, v in keys.items()}, dict(modes), 'no key', nosmi,
              'peaks p50/90/99/max', np.percentile(npk, [50, 90, 99, 100]).round(), flush=True)
    json.dump(res, open(a.out, 'w'))


if __name__ == '__main__':
    main()
