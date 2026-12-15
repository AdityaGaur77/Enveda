"""Shared loader / fusion emulation for T12_WEIGHTS (r5 clean, e160 weights)."""
import hashlib, pickle
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog('rdApp.*')
W = Path('analysis/deepseek/work')
ROOT = Path('.')
MODELS = ('v10', 'v9', 'cp', 'v11')
SHIP_A = np.array([0.48, 0.22, 0.16, 0.14])
SHIP_5 = np.array([0.26, 0.14, 0.14, 0.12])
SHIP_6 = np.array([0.22, 0.10, 0.10, 0.08])


def half(qk):
    return int(hashlib.md5(qk.encode()).hexdigest(), 16) % 2


def z(v):
    v = np.asarray(v, float)
    m, s = np.nanmean(v), np.nanstd(v)
    return (v - m) / s if s > 0 else np.zeros(len(v))


def load():
    clean = pd.read_parquet(W / 'r5_clean150.parquet')
    hold = set(Path('research/r1213/ft/hold_keys.txt').read_text().split())
    qks = sorted(set(clean.key.astype(str)) & hold)
    truth = dict(zip(clean.key.astype(str), clean.truth_skey.astype(str)))
    rows = {str(r['qk']): r for r in pickle.load(open(W / 'r5_scores_300.pkl', 'rb'))['rows']
            if str(r['qk']) in qks}
    rows.update({str(r['qk']): r for r in pickle.load(open(W / 'r5_scores_1000.pkl', 'rb'))['rows']
                 if str(r['qk']) in qks})
    assert set(rows) == set(qks), (len(rows), len(qks))
    pop_df = pd.read_parquet(W / 'r5_pool_cands2_all.parquet', columns=['qk', 'skey', 'pop'])
    pop_df = pop_df[pop_df.qk.astype(str).isin(qks)]
    pop = {(str(a), str(b)): float(c) for a, b, c in zip(pop_df.qk, pop_df.skey, pop_df['pop'])}
    sp = pd.read_parquet(W / 'r5_spectra.parquet')
    sp = sp[sp.key.astype(str).isin(qks)]
    mh, weak = {}, {}
    for k, g in sp.groupby('key'):
        mh[str(k)] = bool(g.adduct.astype(str).eq('[M+H]+').any())
        weak[str(k)] = bool(set(g.pol.astype(str).str.lower()) <= {'positive', 'pos', '+'})
    te = rdMolStandardize.TautomerEnumerator()
    fc, kc = {}, {}

    def formula(s):
        if s not in fc:
            m = Chem.MolFromSmiles(s) if s else None
            fc[s] = rdMolDescriptors.CalcMolFormula(m) if m is not None else None
        return fc[s]

    def mkey(s):
        if s not in kc:
            m = Chem.MolFromSmiles(s) if s else None
            kc[s] = Chem.MolToInchiKey(te.Canonicalize(m))[:14] if m is not None else None
        return kc[s]

    out = []
    for qk in qks:
        r = rows[qk]
        nn = sum(SHIP_A[i] * z(r[m]) for i, m in enumerate(MODELS))
        pv = np.array([pop.get((qk, str(k)), np.nan) for k in r['keys']], float)
        pv = np.where(np.isfinite(pv), pv, np.nanmin(pv) if np.isfinite(pv).any() else 0.0)
        out.append(dict(qk=qk, h=half(qk), keys=[str(k) for k in r['keys']],
                        smi=[str(s) for s in r['smiles']], tkey=truth[qk],
                        S={m: np.asarray(r[m], float) for m in MODELS},
                        san=z(r['san']), nn=nn + 0.25 * z(pv),
                        mh=mh.get(qk, False), weak=weak.get(qk, False),
                        formula=[formula(str(s)) for s in r['smiles']],
                        mkey=[mkey(str(s)) for s in r['smiles']]))
    return out


def prep(d, base, top_n=25):
    """Slots (rank1 locked) + formula groups inside ranks 2..top_n; effective z-matrices as gl_fuse."""
    o = np.argsort(-base, kind='stable')[:top_n]
    smi = [d['smi'][i] for i in o]
    f = [d['formula'][i] for i in o]
    groups = {}
    for i in range(1, len(smi)):
        groups.setdefault(f[i], []).append(i)
    gs = []
    for g in groups.values():
        if len(g) < 2:
            continue
        idx = np.array(g)
        zb = z(1.0 / (np.arange(len(smi)) + 1.0)[idx])
        Zg = np.column_stack([z(d['S'][m][o][idx]) for m in MODELS])
        tpos = None
        if d['tkey'] in [d['keys'][i] for i in o]:
            pos = [d['keys'][i] for i in o].index(d['tkey'])
            if pos in idx:
                tpos = int(np.where(idx == pos)[0][0])
        gs.append(dict(slots=idx, zb=zb, Zg=Zg, tpos=tpos))
    tr0 = None
    if d['tkey'] in [d['keys'][i] for i in o]:
        tr0 = [d['keys'][i] for i in o].index(d['tkey']) + 1
    return dict(qk=d['qk'], h=d['h'], weak=d['weak'], mh=d['mh'], keys=[d['keys'][i] for i in o],
                smi=smi, gs=gs, tr0=tr0, base=base, o=o)


def mrr_one(rec, lam):
    tr = rec['tr0']
    if tr is None:
        return 0.0, 0
    newpos = tr - 1
    for g in rec['gs']:
        if g['tpos'] is None:
            continue
        fused = g['zb'] + g['Zg'] @ np.asarray(lam, float)
        order = np.argsort(-fused, kind='stable')
        newpos = int(g['slots'][int(np.where(order == g['tpos'])[0][0])])
        break
    r = newpos + 1
    return (1.0 / r if r <= 25 else 0.0), r


def mrr_all(recs, lam):
    return np.array([mrr_one(r, lam)[0] for r in recs])


def ceiling(recs):
    out = []
    for rec in recs:
        tr = rec['tr0']
        if tr is None:
            out.append(0.0); continue
        v = 1.0 / tr if tr <= 25 else 0.0
        for g in rec['gs']:
            if g['tpos'] is not None:
                v = 1.0 / (g['slots'][0] + 1)
        out.append(v)
    return np.array(out)
