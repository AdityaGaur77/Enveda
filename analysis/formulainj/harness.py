'''Fake-environment harness for analysis/formulainj/fi_cell.py.

The point of this file is that it runs the REAL inserted cell - it exec()s fi_cell.py against a fake frozen-notebook
namespace (fake chem / fragmod / V / COMP parquet files) and then replays f39's per-molecule body with the patched
pool-popularity block. So what is asserted here is exactly what will run on Kaggle, minus RDKit's chemistry.

Assertions
  A1 neutrality       patched f39 with FI_ON=0 is byte-identical to the unpatched shipped block
  A2 injection fires  FI_ON=1 changes the candidate list and injected structures appear in it
  A3 dedup            every list stays <=25 with unique structures; a mate already held is never duplicated
  A4 rank 1           the incumbent leader keeps rank 1 unless a mate scores STRICTLY higher (ties keep the incumbent)
  A5 fail closed      a mid-run failure leaves the list exactly as the incumbent's and writes the audit

Run: python analysis/formulainj/harness.py
'''
import dataclasses
import json
import os
import shutil
import sys
import tempfile
import time

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

HERE = os.path.dirname(os.path.abspath(__file__))
CELL = os.path.join(HERE, 'fi_cell.py')
NBITS = 256
ADD = 1.007276466

FAMILY = ['CCc1ccccc1O', 'CCc1ccc(O)cc1', 'CCc1cccc(O)c1', 'Cc1ccccc1CO', 'Cc1cccc(CO)c1',
          'Cc1ccc(CO)cc1', 'COc1ccccc1C', 'COc1ccc(C)cc1', 'COc1cccc(C)c1', 'OCC1=CC=CC=C1C']
OTHER = ['CC1CCCCC1O', 'CC1CCCC(O)C1', 'CC1CCC(O)CC1', 'CCCCCCC=O', 'CCCCC(C)=O']
THIRD = ['Cc1ccccc1O', 'Cc1ccc(O)cc1', 'Cc1cccc(O)c1']
FOURTH = ['OC1CCCCC1', 'CC1CCCC1O', 'CC1CCC(O)C1']
SALT = ['CC(=O)[O-].[Na+]', 'CC([O-])=O.[Na+]']   # both desalt to the free acid at pack time, formulas no longer match


# ----------------------------------------------------------------- fake notebook namespace
class FakeChem:
    def neutral_mass(self, mz, adduct):
        return np.asarray(mz, dtype=np.float64) - ADD

    def standardize_smiles(self, smiles):
        # stand-in for casmi.chem.standardize_smiles: keep the largest fragment, which is the one behaviour the
        # cell's pack-time formula guard depends on (a salt desalts, so the group formula no longer describes it)
        m = Chem.MolFromSmiles(str(smiles))
        if m is None:
            return None
        frags = Chem.GetMolFrags(m, asMols=True, sanitizeFrags=True)
        big = max(frags, key=lambda x: x.GetNumHeavyAtoms()) if len(frags) > 1 else m
        return Chem.MolToSmiles(big)

    def score_key(self, smiles):
        return self.standardize_smiles(smiles)

    def mol_props(self, smiles):
        m = Chem.MolFromSmiles(str(smiles))
        if m is None:
            return None
        return (rdMolDescriptors.CalcMolFormula(m), rdMolDescriptors.CalcExactMolWt(m), m.GetNumHeavyAtoms())

    def raw_fingerprint(self, smiles):
        m = Chem.MolFromSmiles(str(smiles))
        if m is None:
            return None
        fp = Chem.RDKFingerprint(m, fpSize=2048)
        return np.array(fp, dtype=np.float32)


class FakeFrag:
    fail = False

    def fragments_for_smiles(self, smiles):
        if FakeFrag.fail:
            raise RuntimeError('fragmod exploded (harness)')
        return np.array([100.0, 150.0])


@dataclasses.dataclass
class FakeCands:
    pid: np.ndarray
    key: list
    smiles: list
    formula: list
    mass: np.ndarray
    n_heavy: np.ndarray
    train_sid: np.ndarray
    fp: np.ndarray
    frags: list
    is_gen: np.ndarray
    gen_sim: np.ndarray
    gen_steps: np.ndarray
    gen_tan: np.ndarray


class FakeEngine:
    def __init__(self, incumbents, qfp):
        self.inc = incumbents            # list of dict(key, smiles, formula, fp)
        self.qfp = qfp
        self.bits = np.ones(2048, dtype=bool)
        self.pool = self
        self.calls = []

    def candidates(self, target, drop_pid=-1, generated=None):
        self.calls.append(float(target))
        n = len(self.inc)
        return FakeCands(
            pid=np.arange(n, dtype=np.int64),
            key=[x['key'] for x in self.inc],
            smiles=[x['smiles'] for x in self.inc],
            formula=[x['formula'] for x in self.inc],
            mass=np.array([x['mass'] for x in self.inc], dtype=np.float64),
            n_heavy=np.full(n, 8, dtype=np.int32),
            train_sid=np.full(n, -1, dtype=np.int64),
            fp=np.stack([x['fp'] for x in self.inc]).astype(np.float32),
            frags=[None] * n,
            is_gen=np.zeros(n, dtype=np.float32),
            gen_sim=np.zeros(n, dtype=np.float32),
            gen_steps=np.zeros(n, dtype=np.float32),
            gen_tan=np.zeros(n, dtype=np.float32),
        )


class FakeV:
    def __init__(self, engine):
        self.E = engine


# ----------------------------------------------------------------- f39 body, shipped and patched
def _tani(a, b):
    inter = float((a * b).sum())
    den = float(a.sum() + b.sum()) - inter
    return inter / (den + 1e-9)


def f39_body(ns, mid, target, unpatched):
    """f39's per-molecule body: candidates -> rank_score -> dedup -> top-25 -> v19 popularity re-rank."""
    E = ns['V'].E
    C = E.candidates(target)
    score = np.array([_tani(C.fp[i], E.qfp) for i in range(len(C.pid))])
    smis, keys, scs, forms, pids_ = [], [], [], [], []
    if len(C.pid):
        order = np.argsort(-score, kind='stable')
        seen = set()
        for i in order:
            k = C.key[i]
            if k in seen:
                continue
            seen.add(k)
            smis.append(C.smiles[i]); keys.append(k); scs.append(float(score[i]))
            forms.append(C.formula[i]); pids_.append(int(C.pid[i]))
            if len(smis) >= 25:
                break
    lib_max = 0.0
    if POOLPOP_MU > 0 and len(scs) > 1:
        s_ = np.asarray(scs, np.float64); z_ = (s_ - s_.mean()) / (s_.std() + 1e-9)
        pid_ = np.asarray(pids_); isg_ = pid_ < 0
        if unpatched:
            f_ = z_ + POOLPOP_MU * np.where(isg_, 0.0, POOL_POP[np.maximum(pid_, 0)])
        else:                                                     # REGISTER.md hunk B
            fi = ns['FI_KEYS']
            isg_ = np.array([p < 0 and k not in fi for p, k in zip(pid_, keys)], bool)
            mate = np.array([k in fi for k in keys], bool)
            f_ = z_ + POOLPOP_MU * np.where(isg_ | mate, 0.0, POOL_POP[np.maximum(pid_, 0)])
        pool_i = np.where(~isg_)[0]; o_ = np.empty(len(pid_), np.int64)
        o_[isg_] = np.where(isg_)[0]; o_[~isg_] = pool_i[np.argsort(-f_[pool_i], kind='stable')]
        smis = [smis[i] for i in o_]; keys = [keys[i] for i in o_]; scs = [float(f_[i]) for i in o_]
        forms = [forms[i] + ('|gen' if isg_[i] else '') for i in o_]
    if not unpatched:                                             # REGISTER.md hunk C
        ns['FI_NOTE'](mid, keys)
    return keys[:25], smis[:25]


POOLPOP_MU = 0.15
POOL_POP = np.linspace(1.0, 0.0, 40)


def mk(bits):
    v = np.zeros(NBITS, dtype=np.float32)
    v[list(bits)] = 1.0
    return v


def inc_set(n, top=50):
    """n incumbents of equal size 60 whose Tanimoto to qfp descends from top/60-.."""
    out = []
    for i in range(n):
        k = max(1, top - 6 * i)
        bits = list(range(k)) + list(range(100, 100 + (60 - k)))
        smi = f'C{i}'
        out.append(dict(key=smi, smiles=smi, formula='C8H10O', mass=122.073, fp=mk(bits), pid=i))
    return out


def mate_bits(k, offset=120):
    return list(range(k)) + list(range(offset, offset + (60 - k)))


# ----------------------------------------------------------------- build the fake COMP parquet files
def write_data(comp, layout):
    te_rows, tr_rows = [], []
    for mid, spec in layout.items():
        for j, (formula_smis, decoy, mz) in enumerate(spec):
            te_rows.append(dict(molecule_id=mid, spectrum_id=f'{mid}-{j}', adduct='[M+H]+', precursor_mz=mz,
                                ms2_mzs=np.array([100.0, 150.0]), base_peak_intensity=1.0))
            for smi in formula_smis:
                # the duplicate row (the annotation we must exclude) is the only one with bpi 1.0, so it is the only
                # train row that reproduces the test spectrum's join key - exactly as on the real visible test
                tr_rows.append(dict(ingest_lib='enveda-180', normalized_smiles=smi,
                                    inchikey14='IK_' + smi, precursor_mz=mz, adduct='[M+H]+',
                                    num_peaks=2, base_peak_intensity=1.0 if smi == decoy else 0.5))
    pd.DataFrame(te_rows).to_parquet(os.path.join(comp, 'test.parquet'))
    pd.DataFrame(tr_rows).to_parquet(os.path.join(comp, 'train.parquet'))
    return te_rows


def exec_cell(comp, V, mols):
    ns = dict(__name__='fi_cell', __builtins__=__builtins__, COMP=comp, chem=FakeChem(),
              fragmod=FakeFrag(), V=FakeV(V), mols=mols, NB_T0=time.time(), print=lambda *a, **k: None)
    with open(CELL, encoding='utf8') as fh:
        src = fh.read()
    exec(compile(src, 'fi_cell.py', 'exec'), ns)
    return ns


# ----------------------------------------------------------------- scenarios
def main():
    work = tempfile.mkdtemp(prefix='fi_harness_')
    comp = os.path.join(work, 'comp')
    os.makedirs(comp)
    os.chdir(work)

    fam = [Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in FAMILY]
    fam = list(dict.fromkeys(fam))
    oth = [Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in OTHER]
    oth = list(dict.fromkeys(oth))
    thd = list(dict.fromkeys(Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in THIRD))
    fth = list(dict.fromkeys(Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in FOURTH))

    def emz(smi):
        return rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(smi)) + ADD

    mz1, mz2a, mz2b, mz3 = emz(fam[0]), emz(thd[0]), emz(fth[0]), emz(oth[0])
    mz4 = emz(SALT[0])
    layout = {
        'm1': [(fam, fam[0], mz1)],                        # one formula, 10 structures, decoy = fam[0]
        'm2': [(thd, thd[0], mz2a), (fth, fth[0], mz2b)],   # two formulas -> rejected
        'm3': [(oth, oth[0], mz3)],
        'm4': [(SALT, SALT[0], mz4)],                      # salt: accepted, but its only mate fails the formula guard
    }
    te = write_data(comp, layout)
    print(f'fixture: {len(te)} test spectra; m1 C8H10O x{len(fam)}, m3 C7H14O x{len(oth)}, '
          f'm2 two formulas (rejected), m4 salt (formula guard)')

    targets = {mid: float(spec[0][2] - ADD) for mid, spec in layout.items()}
    qfp = mk(range(60))

    results = {}

    # ---------------- A1: patched block, FI_ON=0, vs the shipped block
    os.environ['FI_ON'] = '0'
    V0 = FakeEngine(inc_set(8), qfp)
    ns0 = exec_cell(comp, V0, list(layout))
    assert ns0['FI_STATE']['status'] == 'off', ns0['FI_STATE']['status']
    base0 = {m: f39_body(ns0, m, targets[m], unpatched=False) for m in layout}
    baseU = {}
    for m in layout:
        VU = FakeEngine(inc_set(8), qfp)
        nsU = dict(V=FakeV(VU), FI_KEYS=set(), FI_NOTE=lambda *a: None)
        baseU[m] = f39_body(nsU, m, targets[m], unpatched=True)
    A1 = all(base0[m][0] == baseU[m][0] and base0[m][1] == baseU[m][1] for m in layout)
    print(f'A1 neutrality        patched+FI_ON=0 == shipped block : {A1}')

    # ---------------- A1b: FI_DRY=1 builds the table but leaves the candidate lists alone
    os.environ['FI_ON'] = '1'
    os.environ['FI_DRY'] = '1'
    Vd = FakeEngine(inc_set(8), qfp)
    nsd = exec_cell(comp, Vd, list(layout))
    gotd = {m: f39_body(nsd, m, targets[m], unpatched=False) for m in layout}
    auditd = json.load(open('fi_audit.json'))
    A1b = (nsd['FI_STATE']['status'] == 'dry' and auditd['status'] == 'dry'
           and auditd['n_mates'] > 0 and len(Vd.calls) > 0
           and all(gotd[m][0] == baseU[m][0] for m in layout))
    print(f'A1b dry run          table built, lists untouched     : {A1b}  ({auditd["n_mates"]} mates)')
    os.environ['FI_DRY'] = '0'

    # ---------------- A1c: FI_CAP_S expires immediately -> incumbent lists, audit records the stop
    os.environ['FI_CAP_S'] = '1e-9'
    Vc = FakeEngine(inc_set(8), qfp)
    nsc = exec_cell(comp, Vc, list(layout))
    gotc = {m: f39_body(nsc, m, targets[m], unpatched=False) for m in layout}
    A1c = (nsc['FI_STATE']['status'] == 'installed' and nsc['FI_STATE']['budget_stop'] >= 3
           and all(gotc[m][0] == baseU[m][0] for m in layout))
    print(f'A1c budget stop      guard expires -> no injection   : {A1c}  '
          f'({nsc["FI_STATE"]["budget_stop"]} stopped calls)')
    os.environ['FI_CAP_S'] = '0'

    # ---------------- A2/A3/A4a: FI_ON=1, weak mates, small incumbent set
    os.environ['FI_N'] = '40'
    V1 = FakeEngine(inc_set(8), qfp)
    ns1 = exec_cell(comp, V1, list(layout))
    assert ns1['FI_STATE']['status'] == 'installed', ns1['FI_STATE']
    # every mate scores strictly below every incumbent of inc_set(8)
    for key, mates in ns1['FI_MATES'].items():
        for i, mm in enumerate(mates):
            mm['fp'] = mk(mate_bits(max(1, 12 - i), offset=120 + 7 * i))
    got1 = {m: f39_body(ns1, m, targets[m], unpatched=False) for m in layout}

    injected = set()
    for m in ('m1', 'm3'):
        injected |= set(got1[m][0]) - set(baseU[m][0])
    A2 = bool(injected) and any(got1[m][0] != baseU[m][0] for m in ('m1', 'm3'))
    print(f'A2 injection fires   new candidates in list          : {A2}  ({len(injected)} new keys, m1 len '
          f'{len(got1["m1"][0])} vs {len(baseU["m1"][0])})')
    audit2 = json.load(open('fi_audit.json'))

    dedup_ok = True
    for m in layout:
        keys, smis = got1[m]
        dedup_ok &= len(keys) == len(set(keys)) == len(smis) and 1 <= len(keys) <= 25
        dedup_ok &= len(set(smis)) == len(smis)
    # a mate whose key an incumbent already holds must not be duplicated: same key in two molecules
    A3 = dedup_ok and got1['m2'][0] == baseU['m2'][0]      # ambiguous formula -> untouched
    print(f'A3 dedup             <=25, unique, m2 untouched      : {A3}')

    A4a = all(got1[m][0][0] == baseU[m][0][0] for m in layout)
    print(f'A4 rank 1 kept       weaker mates never take rank 1   : {A4a}')

    A3b = (got1['m4'][0] == baseU['m4'][0] and ns1['FI_STATE']['n_pack_dropped'] >= 1)
    print(f'A3b formula guard    salt mate dropped at pack time   : {A3b}  '
          f'({ns1["FI_STATE"]["n_pack_dropped"]} dropped)')

    # ---------------- A4b: one mate strictly outranks the leader
    V2 = FakeEngine(inc_set(8), qfp)
    ns2 = exec_cell(comp, V2, list(layout))
    for key, mates in ns2['FI_MATES'].items():
        for i, mm in enumerate(mates):
            mm['fp'] = mk(mate_bits(60, offset=200 + 8 * i))       # Tanimoto 1.0 to qfp
    got2 = {m: f39_body(ns2, m, targets[m], unpatched=False) for m in layout}
    takeover = {m: got2[m][0][0] not in baseU[m][0] for m in ('m1', 'm3')}
    A4b = all(takeover.values()) and got2['m2'][0] == baseU['m2'][0]
    print(f'A4b rank 1 beaten    a strictly better mate takes 1  : {A4b}')

    # ---------------- A4c: tie keeps the incumbent (strictness)
    V3 = FakeEngine(inc_set(8), qfp)
    ns3 = exec_cell(comp, V3, list(layout))
    for key, mates in ns3['FI_MATES'].items():
        for i, mm in enumerate(mates):
            mm['fp'] = mk(list(range(50)) + list(range(100, 110)))   # exactly the leader's fp
    got3 = {m: f39_body(ns3, m, targets[m], unpatched=False) for m in layout}
    A4c = all(got3[m][0][0] == baseU[m][0][0] for m in layout)
    print(f'A4c tie keeps leader exact tie never evicts rank 1     : {A4c}')

    # ---------------- A5: fail closed mid-run
    V4 = FakeEngine(inc_set(8), qfp)
    ns4 = exec_cell(comp, V4, list(layout))
    FakeFrag.fail = True
    got4 = {m: f39_body(ns4, m, targets[m], unpatched=False) for m in layout}
    FakeFrag.fail = False
    A5 = all(got4[m][0] == baseU[m][0] for m in layout) and bool(ns4['FI_STATE']['errors'])
    print(f'A5 fail closed       error -> incumbent list, audit   : {A5}  '
          f'({len(ns4["FI_STATE"]["errors"])} errors recorded)')

    audit = json.load(open('fi_audit.json'))
    audit_ok = (audit2['status'] == 'installed' and audit2['n_accepted'] >= 2
                and audit2['n_injected'] > 0
                and 'n_top25' in audit2 and 'n_top1' in audit2 and 'molecules' in audit2
                and isinstance(audit, dict))
    print(f'A6 audit             fi_audit.json written            : {audit_ok}  '
          f'(injected {audit2["n_injected"]}, entered top25 {audit2["n_top25"]}, took rank1 {audit2["n_top1"]})')

    # ---------------- install-time failure: no train.parquet
    bare = os.path.join(work, 'bare')
    os.makedirs(bare)
    shutil.copy(os.path.join(comp, 'test.parquet'), os.path.join(bare, 'test.parquet'))
    V5 = FakeEngine(inc_set(8), qfp)
    with open(os.devnull, 'w') as _null:
        _err = sys.stderr
        sys.stderr = _null
        try:
            ns5 = exec_cell(bare, V5, list(layout))       # expected: fails closed, traceback into the audit
        finally:
            sys.stderr = _err
    A7 = ns5['FI_STATE']['status'] == 'error' and bool(ns5['FI_STATE']['errors'])
    got5 = {m: f39_body(ns5, m, targets[m], unpatched=False) for m in layout}
    A7 = A7 and all(got5[m][0] == baseU[m][0] for m in layout)
    print(f'A7 install failure   status=error, list untouched      : {A7}')

    ok = all([A1, A1b, A1c, A2, A3, A3b, A4a, A4b, A4c, A5, audit_ok, A7])
    print('-' * 78)
    print(f'HARNESS {"PASS" if ok else "FAIL"}   fixture={work}')
    shutil.rmtree(work, ignore_errors=True)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
