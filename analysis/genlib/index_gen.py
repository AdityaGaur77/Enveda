"""Index the Tay 2023 generated NP library (100M sampled SMILES, CC0, figshare 22324876) for the truth formulas.
Run: work/fiora_venv/Scripts/python.exe -I -X utf8 analysis/genlib/index_gen.py [nproc]
In : work/genlib/dl/sampled100M.smi (untrusted text; parsed only by regex + RDKit), work/genlib/truths.parquet
Out: work/genlib/idx/sub_XXXX.parquet (smiles_id = 0-based line number, ik14, formula, mass, smiles) for rows whose
     heavy-atom composition (regex on the SMILES string) equals that of a truth and whose RDKit formula equals a
     truth formula.
     Per-part counts of all lines go to the log.
shortcut: full RDKit index of all 100M lines took ~5.5 h on this PC (CPU shared); only truth-composition rows are
keyed. Plain InChIKey14 (standard InChI) instead of the tautomer-canonical metric key (= metric key for 100% of truths).
Rebuild the full index (old full-parse _job in git history of this file) if a deploy needs every formula."""
import os
import re
import sys
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = 'C:/Users/adity/Downloads/Enveda'
SRC = f'{ROOT}/work/genlib/dl/sampled100M.smi'
OUT = f'{ROOT}/work/genlib/idx'
CHUNK = 4_000_000
BLOCK = 50_000
TOK = re.compile(r'\[\d*([A-Z][a-z]?|se|as|[a-z])|(Cl|Br|[BCNOSPFI]|[bcnosp])')
_SIGS = _FORMS = None


def sig(smi):
    """heavy-atom element counts from a SMILES string, e.g. 'C15N1O3' (H and isotopes ignored)."""
    c = Counter()
    for a, b in TOK.findall(smi):
        e = (a or b).capitalize()
        if e != 'H':
            c[e] += 1
    return ''.join(f'{e}{c[e]}' for e in sorted(c))


def _init(sigs, forms):
    global _SIGS, _FORMS
    _SIGS, _FORMS = sigs, forms
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')


def _job(args):
    start, lines = args
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from rdkit.Chem.Descriptors import ExactMolWt
    out = []
    for i, s in enumerate(lines):
        s = s.strip()
        if sig(s) not in _SIGS:
            continue
        try:
            m = Chem.MolFromSmiles(s)
            if m is None:
                continue
            fo = CalcMolFormula(m)
            if fo not in _FORMS:
                continue
            k = Chem.MolToInchiKey(m)[:14]
            if k:
                out.append((start + i, k, fo, ExactMolWt(m), s))
        except Exception:
            continue
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 14
    T = pd.read_parquet(f'{ROOT}/work/genlib/truths.parquet')
    sigs, forms = set(sig(s) for s in T.smiles), set(T.formula)
    assert sig('OC(=O)c1ccccc1Cl') == 'C7Cl1O2' and sig('[13CH3][N+](C)(C)[O-]') == 'C3N1O1'
    t0 = time.time()
    with open(SRC, 'r', encoding='utf-8', errors='replace') as f, Pool(nproc, _init, (sigs, forms)) as pool:
        part, base = 0, 0
        while True:
            lines = [ln for _, ln in zip(range(CHUNK), f)]
            if not lines:
                break
            fn = f'{OUT}/sub_{part:04d}.parquet'
            if not os.path.exists(fn):
                rows = []
                for r in pool.imap(_job, [(base + j, lines[j:j + BLOCK]) for j in range(0, len(lines), BLOCK)]):
                    rows += r
                d = pd.DataFrame(rows, columns=['smiles_id', 'ik14', 'formula', 'mass', 'smiles'])
                d.to_parquet(fn + '.tmp', index=False); os.replace(fn + '.tmp', fn)
                print(time.strftime('%H:%M:%S'), 'part', part, 'lines', base + len(lines), 'kept', len(d),
                      f'{time.time() - t0:.0f}s', flush=True)
            part += 1; base += len(lines)
    print('DONE lines', base, flush=True)


if __name__ == '__main__':
    main()
