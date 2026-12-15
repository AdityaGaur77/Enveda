"""Fake-environment harness for kaggle/p500/e180lib_cell.py (no Kaggle, no real data).

Builds a 4-molecule / 8-row fake input tree, then exercises el_run end to end:
  A  rerun apply, _EL_RANK1 False  -> best new structure at rank 2, incumbent rank 1 kept, 25 long, no dups
  B  rerun apply, _EL_RANK1 True   -> best new structure at rank 1, old rank 1 shifted to 2
  C  commit apply (is_rerun=False, _EL_COMMIT_DRY=False) -> submission replaced, pre-copy kept
  D  commit dry  (is_rerun=False, _EL_COMMIT_DRY=True)  -> submission byte-identical, dry artefact written
  E  injected exception in the scan -> fails closed (commit run raises, rerun returns), bytes kept

Run: python analysis/e180lib/harness.py
"""
import csv, json, os, shutil, sys, tempfile
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
CELL = os.path.join(HERE, '..', '..', 'kaggle', 'p500', 'e180lib_cell.py')
BINS = 60.0 + 2.0 * np.arange(80)                  # 80 bins, 2 Da apart, all below every precursor + 1
UNREL = 61.0 + 2.0 * np.arange(80)                 # disjoint bins: cosine 0
BASE = ['CCO', 'CCN', 'CCC', 'c1ccccc1O', 'c1ccccc1N', 'CC(=O)O', 'CC(=O)N', 'CC(C)O', 'CC(C)N', 'c1ccncc1',
        'c1ccccc1', 'CCCC', 'CCCCC', 'CCCCCC', 'OCC(O)CO', 'CC(=O)OC', 'COC(=O)C', 'NCC(=O)O', 'OC(=O)CC(=O)O',
        'c1ccc(O)cc1', 'c1ccc(N)cc1', 'CCS', 'CCCl', 'CCBr', 'CCOCC']
N1 = 'OC(=O)c1ccccc1'                              # new structure inserted at cos ~0.971
INC = 'Oc1ccccc1'                                  # same metric key as BASE[3]
ANN1, ANN2, ANN4 = 'CCCCCCCCCC', 'CCCCCCCCC', 'CC(=O)Oc1ccccc1C(=O)O'
LOW = 'CCCCCCCC'


def load():
    g = {'__name__': 'e180lib_under_test', '__file__': CELL}
    exec(compile(open(CELL, encoding='utf-8').read(), CELL, 'exec'), g)
    return g


def peaks(kind, prec):
    if kind == 'flat':
        return BINS.copy(), np.ones(len(BINS))
    if kind == 'dip':                              # 46 full + 34 at 0.35 -> modified cos ~0.972, non-self
        return BINS.copy(), np.r_[np.ones(46), np.full(34, 0.35)]
    if kind == 'unrel':
        return UNREL.copy(), np.ones(len(UNREL))
    raise ValueError(kind)


def rows():
    """(molecule_id, precursor, adduct, bpi, kind) for the fake test spectra."""
    return [('M1', 300.0, '[M+H]+', 100.0, 'flat'), ('M2', 320.0, '[M+H]+', 110.0, 'flat'),
            ('M3', 400.0, '[M+H]+', 130.0, 'flat'), ('M4', 340.0, '[M+H]+', 120.0, 'flat')]


def build(root):
    inp, work = os.path.join(root, 'input'), os.path.join(root, 'work')
    os.makedirs(inp), os.makedirs(work)
    tr = []

    def add(lib, ik, smi, prec, bpi, kind, npk=80):
        mz, it = peaks(kind, prec)
        tr.append(dict(ingest_lib=lib, inchikey14=ik, normalized_smiles=smi, adduct='[M+H]+', precursor_mz=prec,
                       num_peaks=npk, base_peak_intensity=bpi, ms2_mzs=mz, ms2_normalized_intensities=it))

    add('enveda-180', 'IK_ANN1', ANN1, 300.0, 100.0, 'flat')     # M1's own duplicate row (cos 1, self)
    add('enveda-180', 'IK_N1', N1, 300.004, 200.0, 'dip')        # M1: the new structure at cos 0.971
    add('enveda-180', 'IK_LOW', LOW, 300.002, 220.0, 'unrel')    # M1: below the cosine gate
    add('other-lib', 'IK_X', 'CCCCCCCCO', 300.0, 240.0, 'dip')   # must be filtered out (ingest_lib)
    add('enveda-180', 'IK_ANN2', ANN2, 320.0, 110.0, 'flat')     # M2's own duplicate row
    add('enveda-180', 'IK_INC', INC, 320.003, 210.0, 'dip')      # M2: best hit already in the incumbent list
    add('enveda-180', 'IK_INC', INC, 320.006, 230.0, 'unrel')    # M2: same structure, second row
    add('enveda-180', 'IK_ANN4', ANN4, 340.0, 120.0, 'flat')     # M4's own duplicate row
    add('enveda-180', 'IK_ANN4', ANN4, 340.005, 220.0, 'dip')    # M4: annotation under another row, cos 0.971
    t = pd.DataFrame(tr)
    t['ms2_mzs'] = t.ms2_mzs.map(lambda a: list(map(float, a)))
    t['ms2_normalized_intensities'] = t.ms2_normalized_intensities.map(lambda a: list(map(float, a)))
    pq.write_table(pa.Table.from_pandas(t, preserve_index=False), os.path.join(inp, 'train.parquet'))

    te = []
    for mid, prec, add_, bpi, kind in rows():
        mz, it = peaks(kind, prec)
        te.append(dict(molecule_id=mid, adduct=add_, precursor_mz=prec, base_peak_intensity=bpi,
                       ms2_mzs=list(map(float, mz)), ms2_normalized_intensities=list(map(float, it))))
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(te), preserve_index=False), os.path.join(inp, 'test.parquet'))

    path = os.path.join(work, 'submission.csv')
    with open(path, 'w', newline='') as h:
        w = csv.writer(h, lineterminator='\n')
        w.writerow(['molecule_id', 'smiles'])
        for mid in ('M1', 'M2', 'M3', 'M4'):
            w.writerow([mid, ';'.join(BASE)])
    return inp, work, path


def parse(path):
    with open(path, newline='') as h:
        r = list(csv.reader(h))
    assert r[0] == ['molecule_id', 'smiles'], r[0]
    return {x[0]: x[1].split(';') for x in r[1:] if x}


def read(p):
    with open(p, 'rb') as h:
        return h.read()


def fresh(src, dst):
    os.makedirs(dst)
    shutil.copy2(src, os.path.join(dst, 'submission.csv'))
    return dst


def main():
    root = tempfile.mkdtemp(prefix='e180lib_harness_')
    inp, work, sub = build(root)
    before = read(sub)
    base = parse(sub)
    blines = before.split(b'\n')
    out = {}

    def check(name, cond, detail=''):
        out[name] = bool(cond)
        print(('PASS ' if cond else 'FAIL ') + name + (('  ' + detail) if detail else ''))
        assert cond, name

    # A: rerun, RANK1 off --------------------------------------------------
    g = load()
    w = fresh(sub, os.path.join(root, 'wA'))
    A = g['el_run'](work=w, inp=inp, is_rerun=True)
    after, dry = read(os.path.join(w, 'submission.csv')), read(os.path.join(w, 'e180lib_dry.csv'))
    P, alines = parse(os.path.join(w, 'submission.csv')), after.split(b'\n')
    check('A applied', A['status'].startswith('applied'), A['status'])
    check('A submission == dry', after == dry)
    check('A one molecule changed', A['changed'] == 1 and A['protected'] == 3, str((A['changed'], A['protected'])))
    check('A rank1 kept', P['M1'][0] == BASE[0], P['M1'][0])
    check('A new structure at rank 2', P['M1'][1] == N1, P['M1'][1])
    check('A list length 25', len(P['M1']) == 25, str(len(P['M1'])))
    check('A no duplicate structure', len(set(P['M1'])) == 25)
    check('A untouched molecules byte-identical',
          all(blines[i + 1] == alines[i + 1] for i, m in enumerate(('M1', 'M2', 'M3', 'M4')) if m != 'M1'))
    check('A already_in_incumbent', A['already_in_incumbent'] == 1, str(A['already_in_incumbent']))
    check('A best_is_annotation', A['best_is_annotation'] == 1, str(A['best_is_annotation']))
    check('A no_ref_rows', A['no_ref_rows'] == 1, str(A['no_ref_rows']))
    check('A nothing_new', A['nothing_new'] == 2, str(A['nothing_new']))
    check('A inserted', A['inserted'] == 1, str(A['inserted']))
    check('A frac_best_ge_090', A['frac_best_ge_090'] == 1.0, str(A['frac_best_ge_090']))
    check('A best_cos median', 0.96 <= A['best_cos']['p50'] <= 0.98, json.dumps(A['best_cos']))
    check('A audit written', json.load(open(os.path.join(w, 'e180lib_audit.json')))['changed'] == 1)
    check('A pre-copy kept', read(os.path.join(w, 'submission_pre_e180lib.csv')) == before)

    # B: RANK1 on ----------------------------------------------------------
    g = load(); g['_EL_RANK1'] = True
    w = fresh(sub, os.path.join(root, 'wB'))
    B = g['el_run'](work=w, inp=inp, is_rerun=True)
    P = parse(os.path.join(w, 'submission.csv'))
    check('B applied', B['status'].startswith('applied'), B['status'])
    check('B new structure at rank 1', P['M1'][0] == N1, P['M1'][0])
    check('B old rank 1 shifted to 2', P['M1'][1] == BASE[0], P['M1'][1])
    check('B list length 25', len(P['M1']) == 25 and len(set(P['M1'])) == 25)

    # C: commit apply ------------------------------------------------------
    g = load()
    w = fresh(sub, os.path.join(root, 'wC'))
    C = g['el_run'](work=w, inp=inp, is_rerun=False)
    check('C commit applied by default', C['status'].startswith('applied'), C['status'])
    check('C submission == dry != before', read(os.path.join(w, 'submission.csv')) ==
          read(os.path.join(w, 'e180lib_dry.csv')) != before)
    check('C pre-copy kept', read(os.path.join(w, 'submission_pre_e180lib.csv')) == before)

    # D: commit dry --------------------------------------------------------
    g = load(); g['_EL_COMMIT_DRY'] = True
    w = fresh(sub, os.path.join(root, 'wD'))
    D = g['el_run'](work=w, inp=inp, is_rerun=False)
    check('D dry status', 'dry run' in D['status'], D['status'])
    check('D submission byte-identical', read(os.path.join(w, 'submission.csv')) == before)
    check('D dry artefact written', read(os.path.join(w, 'e180lib_dry.csv')) != before)

    # E: injected exception ------------------------------------------------
    g = load()

    def boom(*a, **k):
        raise RuntimeError('injected scan failure')
    g['_el_scan'] = boom
    w = fresh(sub, os.path.join(root, 'wE'))
    try:
        g['el_run'](work=w, inp=inp, is_rerun=False)
        raised = False
    except RuntimeError as e:
        raised = 'injected' in str(e)
    check('E commit run raises', raised)
    check('E submission byte-identical', read(os.path.join(w, 'submission.csv')) == before)
    check('E dry fallback == before', read(os.path.join(w, 'e180lib_dry.csv')) == before)
    check('E audit failed closed',
          json.load(open(os.path.join(w, 'e180lib_audit.json')))['status'].startswith('failed closed'))
    w = fresh(sub, os.path.join(root, 'wE2'))
    R = g['el_run'](work=w, inp=inp, is_rerun=True)
    check('E rerun returns, bytes kept', R['status'].startswith('failed closed') and
          read(os.path.join(w, 'submission.csv')) == before)

    print('\n%d/%d checks passed; artefacts in %s' % (sum(out.values()), len(out), root))
    return 0 if all(out.values()) else 1


if __name__ == '__main__':
    sys.exit(main())
