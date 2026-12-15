"""PubChem depositor features per candidate: who sells or catalogues each compound.

Streams SID-Map.gz (SID, source name, external id, CID) and builds per-CID:
  flags (uint8 bits): 1 NP-specialist vendor, 2 bioactive-library vendor, 4 HMDB, 8 NPAtlas, 16 TCM DB, 32 any vendor
  nvend (uint16): number of vendor substance records (saturating)
Then aligns them to the candidate pool (pool_cid.npy) and the PubChem tier (pc_cid.npy) of the public datasets.
Outputs in ext/pubchem_sources/: pool_vflags.npy, pool_nvend.npy, pc_vflags.npy, pc_nvend.npy.
"""
import json
import time

import numpy as np
import pandas as pd

D = r'C:/Users/adity/Downloads/Enveda/ext/pubchem_sources/'
POP = r'C:/Users/adity/Downloads/Enveda/ext/dmitriigluzdov__casmi26-pubchem-popularity-prior/'

NP_SPECIALIST = {'ChemFaces', 'BioCrick', 'Biopurify Phytochemicals', 'Shanghai Tauto Biotech Co., Ltd', 'Herbest Bio-Tech',
                 'Planta Analytica, Inc.', 'BioAustralis Fine Chemicals', 'Nature Science Technologies Ltd',
                 'Qingdao Wanyuan Mountain Biotech Co.,Ltd', 'Wuhan Korobio Chemicals Co., Ltd.',
                 'Nanjing Kaiyuan Biochemical Engineering Co.,Ltd.', 'Chirial Bio-material Co., Ltd.', 'Natureferm'}
BIOACTIVE = {'MedChemexpress MCE', 'TargetMol', 'Selleck Chemicals', 'AbMole Bioscience', 'ApexBio Technology',
             'Adooq BioScience', 'Cayman Chemical', 'Tocris Bioscience', 'Santa Cruz Biotechnology, Inc.', 'Biorbyt',
             'BOC Sciences', 'Axon Medchem', 'AOBIOUS INC', 'Calbiochem', 'Hello Bio', 'Biosynth', 'LGC Standards'}

st = json.load(open(D + 'sourcetable.json'))
cols = st['Table']['Columns']['Column']; rows = st['Table']['Row']
iN, iC = cols.index('Source Name'), cols.index('Source Category')
vendors = {r['Cell'][iN] for r in rows if 'Chemical Vendors' in str(r['Cell'][iC])}

MAXCID = 200_000_000
flags = np.zeros(MAXCID, np.uint8)
nvend = np.zeros(MAXCID, np.uint16)
bits_of = {}
t0 = time.time(); n = 0
import sys
reader = pd.read_csv(sys.stdin, sep='	', header=None, names=['src', 'cid'],
                     dtype={'src': 'category', 'cid': 'float64'}, chunksize=10_000_000, quoting=3, on_bad_lines='skip')
for ch in reader:
    ch = ch[ch.cid.notna()]
    cats = ch.src.cat.categories
    cb = np.zeros(len(cats), np.uint8)
    for j, s in enumerate(cats):
        if s not in bits_of:
            b = 0
            if s in NP_SPECIALIST: b |= 1
            if s in BIOACTIVE: b |= 2
            if 'Human Metabolome Database' in s or s.startswith('HMDB'): b |= 4
            if s == 'The Natural Products Atlas': b |= 8
            if s == 'Traditional Medicine Medicinal Chemistry DB': b |= 16
            if s in vendors: b |= 32
            bits_of[s] = b
        cb[j] = bits_of[s]
    b = cb[ch.src.cat.codes.values]
    cid = ch.cid.values.astype(np.int64)
    keep = (b > 0) & (cid < MAXCID)
    np.bitwise_or.at(flags, cid[keep], b[keep])
    v = keep & ((b & 32) > 0)
    np.add.at(nvend, cid[v], 1)
    n += len(ch)
    print(f'{n:,} rows {time.time() - t0:.0f}s | flagged cids {(flags > 0).sum():,}', flush=True)
np.minimum(nvend, 65000, out=nvend)
print('HMDB source names:', [s for s in bits_of if bits_of[s] & 4][:5])
for tag, cidf in [('pool', POP + 'pool_cid.npy'), ('pc', POP + 'pc_cid.npy')]:
    c = np.load(cidf, mmap_mode='r').astype(np.int64)
    ok = (c > 0) & (c < MAXCID)
    fl = np.zeros(len(c), np.uint8); nv = np.zeros(len(c), np.uint16)
    fl[ok] = flags[c[ok]]; nv[ok] = nvend[c[ok]]
    np.save(D + f'{tag}_vflags.npy', fl); np.save(D + f'{tag}_nvend.npy', nv)
    print(tag, len(c), {name: float(((fl & bit) > 0).mean()) for name, bit in
                         [('np_spec', 1), ('bioactive', 2), ('hmdb', 4), ('npatlas', 8), ('tcm', 16), ('vendor', 32)]})
print('done', f'{time.time() - t0:.0f}s')
