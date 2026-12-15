"""Local harness for kaggle/p500/formula_cell.py: a fake 3-molecule environment, executed exactly like the notebook cell.

    python analysis/formula/harness.py

Builds (in a temp dir):
  input/test.parquet   FT-0001 (known formula C10H16O), FT-0002 (broken precursor -> must stay untouched),
                       FT-0003 (formula whose only enveda-180 structure is the decoy -> empty-universe guard)
  input/train.parquet  enveda-180 rows: one exact duplicate (the decoy) per test spectrum + same-formula alternatives,
                       plus decoys filed under another ingest_lib (must be ignored)
  work/submission.csv  FT-0001 rank 1 is a WRONG-formula structure, rank 6 is the same-formula camphor,
                       rank 8 is a second same-formula isomer
Checks: hybrid drops the wrong formula and promotes camphor to rank 1, the decoy never appears, untouched molecules are
byte-identical, pure mode returns only same-formula structures, lookup mode puts the duplicate row's own structure at
rank 1 and ranks the rest by sibling cosine, the commit run applies (and the _FT_COMMIT_DRY switch still works), a
broken input fails closed in both the rerun and the commit path, and the frag_rescore path (module present in ROOT) is
really used.
"""
import importlib.util, json, os, shutil, sys, time
from pathlib import Path

import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
CELL = HERE.parents[1] / 'kaggle' / 'p500' / 'formula_cell.py'
TMP = HERE / 'harness_work'
FRAG = HERE.parents[1] / 'analysis' / 'hardbench' / 'vendor' / 'frag_rescore.py'

from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
RDLogger.DisableLog('rdApp.*')

PROTON = 1.007276466
DECOY = 'CC1(C)C2CCC(C2)(C)C1=O'                   # C10H16O - the duplicate row's structure (the decoy)
CANDIDATES = [
    ('CCO', 'wrong'), ('c1ccccc1', 'wrong'), ('C1CCCCC1', 'wrong'), ('CC(=O)O', 'wrong'),
    ('CN1C=NC2=C1C(=O)N(C)C(=O)N2C', 'wrong'),     # caffeine C8H10N4O2
    ('CC1(C)C2CCC1(C)C(=O)C2', 'same'),           # camphor C10H16O, rank 6 of the incumbent list
    ('OCC1=CC=CC=C1', 'wrong'), ('CC1C(=O)C2CCC1C2(C)C', 'same'),   # C10H16O, rank 8 of the incumbent list
    ('CC(C)=CCCC(C)=CCO', 'wrong'),
]
SAME_UNIVERSE = ['O=C(C1CC1C)C1CCCC1']             # another C10H16O enveda-180 structure (backfill material)
DECOY3 = 'O=C(O)c1ccccc1'                          # benzoic acid, C7H6O2, the only enveda-180 structure of FT-0003
# lookup: sibling spectra for the annotation (DECOY) and for camphor, same adduct/precursor window, cos 0.95 / 0.90
MZ_Q = [50.0, 95.0, 123.0]
IT_Q = [1.0, 0.5, 0.25]
MZ_SIB = [50.0, 95.0, 123.0, 140.0]
IT_SIB_ANN = [1.0, 0.5, 0.25, 0.189]               # cos to MZ_Q/IT_Q ~ 0.95
IT_SIB_CAM = [1.0, 0.5, 0.25, 0.411]               # cos to MZ_Q/IT_Q ~ 0.90


def ik14(smi):
    m = Chem.MolFromSmiles(smi)
    return Chem.MolToInchiKey(m)[:14]


def formula(smi):
    return rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(smi))


def mass(smi):
    return rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(smi))


def spectra(mz_list, it_list):
    return np.asarray(mz_list, float), np.asarray(it_list, float)


def build(root):
    inp, work = root / 'input', root / 'work'
    for d in (inp, work):
        d.mkdir(parents=True, exist_ok=True)
    f1, f3 = formula(DECOY), formula(DECOY3)
    same = [s for s, tag in CANDIDATES if formula(s) == f1]
    assert DECOY not in same and len(same) >= 2, same
    # the incumbent list: wrong formula at ranks 1-5, same formula at rank 6 and rank 8 (unique strings)
    order = [s for s, _ in CANDIDATES]
    L1 = order[:5] + [same[0], order[6], same[1], order[8]]
    L1 = [s for i, s in enumerate(L1) if s not in L1[:i]]
    assert len(L1) == 9 and L1.index(same[0]) == 5 and L1.index(same[1]) == 7, L1
    L2 = ['CCO', 'c1ccccc1', same[0]]
    L3 = ['CCO', 'c1ccccc1', 'C1CCCCC1']     # no same-formula candidate: with an empty universe the list must survive
    rows = {'FT-0001': L1, 'FT-0002': L2, 'FT-0003': L3}

    mz1 = round(mass(DECOY) + PROTON, 4)
    mz3 = round(mass(DECOY3) + PROTON, 4)
    m, i = spectra([50.0, 95.0, 123.0], [1.0, 0.5, 0.25])
    te = pd.DataFrame([
        dict(molecule_id='FT-0001', spectrum_id='FT-0001-1', ms2_mzs=m, ms2_normalized_intensities=i,
             base_peak_intensity=100.0, adduct='[M+H]+', ionization_mode='positive', instrument_type='timsTOF',
             precursor_mz=mz1),
        dict(molecule_id='FT-0002', spectrum_id='FT-0002-1', ms2_mzs=m, ms2_normalized_intensities=i,
             base_peak_intensity=100.0, adduct='[M+H]+', ionization_mode='positive', instrument_type='timsTOF',
             precursor_mz=999.1234),                    # broken: matches no train row
        dict(molecule_id='FT-0003', spectrum_id='FT-0003-1', ms2_mzs=m, ms2_normalized_intensities=i,
             base_peak_intensity=100.0, adduct='[M+H]+', ionization_mode='positive', instrument_type='timsTOF',
             precursor_mz=mz3),
    ])
    te.to_parquet(inp / 'test.parquet', index=False)

    def row(smi, lib, prec, npk, bpi, adduct='[M+H]+', mz=None, it=None):
        return dict(ingest_lib=lib, normalized_smiles=smi, inchikey14=ik14(smi), molecular_formula=formula(smi),
                    ionization_mode='positive', instrument_type='timsTOF', adduct=adduct, precursor_mz=prec,
                    num_peaks=npk, base_peak_intensity=bpi,
                    ms2_mzs=np.asarray(mz if mz is not None else MZ_Q, float),
                    ms2_normalized_intensities=np.asarray(it if it is not None else IT_Q, float))

    tr = [row(DECOY, 'enveda-180', mz1, 3, 100.0, mz=MZ_Q, it=IT_Q),      # the duplicate row (the decoy)
          row(DECOY, 'enveda-180', mz1, 4, 90.0, mz=MZ_SIB, it=IT_SIB_ANN),   # another row of the annotation, cos 0.95
          row(DECOY3, 'enveda-180', mz3, 3, 100.0),                      # the duplicate row of FT-0003
          row(DECOY, 'gnps', mz1, 3, 100.0),                             # same decoy in another library: ignored
          row('CCO', 'enveda-180', 47.1, 2, 5.0)]                        # a structure of another formula
    for k, smi in enumerate(same + SAME_UNIVERSE + [DECOY]):                # the same-formula alternatives
        tr.append(row(smi, 'enveda-180', 200.0 + k * 0.5, 4, 50.0 + k))
    tr.append(row(same[0], 'enveda-180', mz1, 4, 91.0, mz=MZ_SIB, it=IT_SIB_CAM))   # camphor sibling, cos 0.90
    pd.DataFrame(tr).to_parquet(inp / 'train.parquet', index=False)
    with open(work / 'submission.csv', 'w', encoding='utf-8', newline='') as h:
        h.write('molecule_id,smiles\n')
        for mid, L in rows.items():
            h.write(mid + ',' + ';'.join(L) + '\n')
    return dict(rows=rows, same=same, f1=f1, f3=f3, mz1=mz1, mz3=mz3)


def run_cell(root, mode='hybrid', rerun=True, pipeline_done=True, nb_t0=None, root_override=None, commit_dry=False):
    src = CELL.read_text(encoding='utf-8')
    assert src.count("_FT_MODE = 'hybrid'") == 1
    if mode != 'hybrid':
        src = src.replace("_FT_MODE = 'hybrid'", "_FT_MODE = %r" % mode)
    if commit_dry:
        assert src.count('_FT_COMMIT_DRY = False') == 1
        src = src.replace('_FT_COMMIT_DRY = False', '_FT_COMMIT_DRY = True')
    ns = {'__name__': '__main__', 'ROOT': str(root_override or (root / 'work')), 'INPUT': str(root / 'input'),
          'NB_T0': time.time() if nb_t0 is None else nb_t0, 'IS_RERUN': rerun, 'PIPELINE_DONE': pipeline_done}
    exec(compile(src, str(CELL), 'exec'), ns)
    return ns


def lines(work):
    return (Path(work) / 'submission.csv').read_text(encoding='utf-8').split('\n')


def parse(work):
    return ns_parse((Path(work) / 'submission.csv').read_bytes())


def ns_parse(raw):
    import csv, io as _io
    rd = csv.reader(_io.StringIO(raw.decode('utf-8')))
    assert next(rd) == ['molecule_id', 'smiles']
    return {r[0]: r[1].split(';') for r in rd}


def main(keep=False):
    if TMP.exists() and not keep:
        shutil.rmtree(TMP)
    root = TMP
    env = build(root)
    work = root / 'work'
    orig = (work / 'submission.csv').read_bytes()
    out = []

    # ---------------- 1. hybrid, scoring rerun, WITHOUT frag_rescore (Tanimoto fallback)
    ns = run_cell(root, mode='hybrid')
    audit = json.loads((work / 'formula_audit.json').read_text())
    sub = ns_parse((work / 'submission.csv').read_bytes())
    assert audit['status'] == 'applied (rerun)', audit['status']
    assert audit['accepted'] == 2 and audit['rejected'] == 1, (audit['accepted'], audit['rejected'])
    assert 'frag' in audit and 'tanimoto' in audit['frag'], audit.get('frag')
    L = sub['FT-0001']
    cam = env['same'][0]
    assert L[0] == cam, ('rank 6 not promoted', L[0], cam)
    assert env['rows']['FT-0001'][0] not in L, 'wrong-formula rank 1 survived'
    assert all(formula(s) == env['f1'] for s in L), [formula(s) for s in L]
    assert DECOY not in L, 'the decoy was backfilled'
    assert len(set(L)) == len(L) and 1 <= len(L) <= 25, L
    assert all(s in L for s in env['same']), L
    assert L == env['same'] + SAME_UNIVERSE, ('backfill order/fill', L, env['same'] + SAME_UNIVERSE)
    old = lines(work)
    assert old[2] == 'FT-0002,' + ';'.join(env['rows']['FT-0002']), 'FT-0002 line not byte-identical'
    assert old[3] == 'FT-0003,' + ';'.join(env['rows']['FT-0003']), 'FT-0003 line not byte-identical'
    assert audit['per_molecule']['FT-0002']['status'].startswith('skipped'), audit['per_molecule']['FT-0002']
    assert audit['empty_guard'] == 1 and 'empty_universe' in audit['per_molecule']['FT-0003']['status']
    assert audit['per_molecule']['FT-0001']['n_dropped'] == len(env['rows']['FT-0001']) - len(env['same'])
    assert (work / 'submission_pre_formula.csv').read_bytes() == orig
    out.append('hybrid  ok  FT-0001 %d -> %d slots, rank1=%r, accepted=%d rejected=%d, dropped=%d backfilled=%d, '
               'FT-0002/3 byte-identical' % (len(env['rows']['FT-0001']), len(L), L[0], audit['accepted'],
                                             audit['rejected'], audit['n_dropped'], audit['n_backfilled']))
    hyb = {m: list(v) for m, v in sub.items()}

    # ---------------- 2. pure probe, fresh work copy
    (work / 'submission.csv').write_bytes(orig)
    (work / 'submission_pre_formula.csv').unlink(missing_ok=True)
    ns = run_cell(root, mode='pure')
    audit = json.loads((work / 'formula_audit.json').read_text())
    sub = ns_parse((work / 'submission.csv').read_bytes())
    L = sub['FT-0001']
    assert all(formula(s) == env['f1'] for s in L), [formula(s) for s in L]
    assert DECOY not in L and cam in L and len(L) <= 25, L
    assert sub['FT-0002'] == env['rows']['FT-0002'] and sub['FT-0003'] == env['rows']['FT-0003']
    assert not set(L) & {s for s, t in CANDIDATES if t == 'wrong'}
    out.append('pure    ok  FT-0001 -> %r (all %s, decoy absent, 3/3 universe entries), no incumbent leakage'
               % (L, env['f1']))

    # ---------------- 2b. lookup probe: rank 1 = the duplicate row's own structure, then sibling-cosine ranking
    (work / 'submission.csv').write_bytes(orig)
    ns = run_cell(root, mode='lookup')
    audit = json.loads((work / 'formula_audit.json').read_text())
    sub = ns_parse((work / 'submission.csv').read_bytes())
    L = sub['FT-0001']; pm1 = audit['per_molecule']['FT-0001']
    assert L[0] == DECOY, ('rank 1 is not the annotation', L[:2])
    assert L.count(DECOY) == 1 and sum(ik14(s) == ik14(DECOY) for s in L) == 1, ('annotation twice', L)
    assert len(set(L)) == len(L) and 1 <= len(L) <= 25 and all(s and ';' not in s for s in L), L
    assert L == [DECOY, cam, env['same'][1], SAME_UNIVERSE[0]], ('ranking', L)
    assert abs(pm1['cos_best_annotation'] - 0.95) < 0.02, pm1
    assert abs(pm1['cos_best_other'] - 0.90) < 0.02, pm1
    assert pm1['annotation_found'] is True and pm1['annotation_rows'] == 3, pm1
    assert sub['FT-0002'] == env['rows']['FT-0002'], 'unconfirmed molecule changed'
    assert lines(work)[2] == 'FT-0002,' + ';'.join(env['rows']['FT-0002']), 'FT-0002 line not byte-identical'
    out.append('lookup  ok  FT-0001 -> %r (rank 1 = the duplicate row, cos_best_annotation=%.3f, cos_best_other=%.3f, '
               '%d annotation rows), FT-0002 byte-identical' % (L, pm1['cos_best_annotation'], pm1['cos_best_other'],
                                                               pm1['annotation_rows']))

    # ---------------- 3a. commit run, default (_FT_COMMIT_DRY = False): applies, same bytes as the rerun
    (work / 'submission.csv').write_bytes(orig)
    ns = run_cell(root, mode='hybrid', rerun=False, pipeline_done=False)
    audit = json.loads((work / 'formula_audit.json').read_text())
    assert audit['status'] == 'applied', audit['status']
    assert audit['rerun'] is False
    assert ns_parse((work / 'submission.csv').read_bytes()) == hyb, 'commit apply differs from the rerun result'
    assert ns_parse((work / 'formula_dry.csv').read_bytes()) == hyb, 'dry artifact differs from the applied result'
    assert (work / 'submission_pre_formula.csv').read_bytes() == orig
    out.append('commit-apply ok  submission.csv == the rerun lists, formula_dry.csv identical, status=%r'
               % audit['status'])

    # ---------------- 3b. commit run with _FT_COMMIT_DRY = True: the old dry-run path, submission.csv untouched
    (work / 'submission.csv').write_bytes(orig)
    (work / 'formula_dry.csv').unlink(missing_ok=True)
    ns = run_cell(root, mode='hybrid', rerun=False, pipeline_done=False, commit_dry=True)
    audit = json.loads((work / 'formula_audit.json').read_text())
    assert audit['status'].startswith('commit dry run'), audit['status']
    assert (work / 'submission.csv').read_bytes() == orig, 'commit dry run touched submission.csv'
    assert ns_parse((work / 'formula_dry.csv').read_bytes()) == hyb, 'dry artifact differs from the hybrid result'
    out.append('commit-dry ok  submission.csv byte-identical, formula_dry.csv == the hybrid lists')

    # ---------------- 4. fail closed: broken input in the scoring rerun keeps the bytes
    (work / 'submission.csv').write_bytes(orig)
    shutil.move(str(root / 'input' / 'test.parquet'), str(root / 'test.parquet.bak'))
    ns = run_cell(root, mode='hybrid', rerun=True)
    audit = json.loads((work / 'formula_audit.json').read_text())
    assert audit['status'].startswith('failed closed'), audit['status']
    assert (work / 'submission.csv').read_bytes() == orig, 'fail-closed run changed submission.csv'
    shutil.move(str(root / 'test.parquet.bak'), str(root / 'input' / 'test.parquet'))
    out.append('closed  ok  missing test.parquet -> %r, submission.csv byte-identical' % audit['exception'][:60])

    # ---------------- 4b. same break in the COMMIT run: raises, but a dry artifact exists and submission.csv is intact
    (work / 'submission.csv').write_bytes(orig)
    (work / 'formula_dry.csv').unlink(missing_ok=True)
    shutil.move(str(root / 'input' / 'test.parquet'), str(root / 'test.parquet.bak'))
    try:
        run_cell(root, mode='hybrid', rerun=False, pipeline_done=False)
        raise AssertionError('the commit run did not raise')
    except FileNotFoundError:
        pass
    assert (work / 'formula_dry.csv').read_bytes() == orig, 'commit failure wrote no dry artifact'
    assert (work / 'submission.csv').read_bytes() == orig
    shutil.move(str(root / 'test.parquet.bak'), str(root / 'input' / 'test.parquet'))
    out.append('closed* ok  commit run raised FileNotFoundError, formula_dry.csv written, submission.csv untouched')

    # ---------------- 5. same input, the frag_rescore module present in ROOT: the primary scorer is used
    (work / 'submission.csv').write_bytes(orig)
    shutil.copy(FRAG, work / 'frag_rescore.py')
    ns = run_cell(root, mode='hybrid')
    audit = json.loads((work / 'formula_audit.json').read_text())
    sub = ns_parse((work / 'submission.csv').read_bytes())
    assert audit['status'] == 'applied (rerun)' and 'frag' not in audit and 'scorer_fallback' not in audit, audit
    assert sub['FT-0001'][0] == cam, sub['FT-0001'][0]
    assert all(formula(s) == env['f1'] for s in sub['FT-0001'])
    out.append('frag    ok  frag_rescore used (no fallback), FT-0001 rank1=%r' % sub['FT-0001'][0])
    (work / 'frag_rescore.py').unlink()

    # ---------------- 6. guard: the module-level flags the variant builder toggles
    src = CELL.read_text(encoding='utf-8')
    assert src.count("_FT_MODE = 'hybrid'") == 1 and src.count('_FT_ON = True') == 1
    assert src.count('_FT_COMMIT_DRY = False') == 1
    out.append('flags   ok  _FT_MODE (1x, hybrid), _FT_ON (1x) and _FT_COMMIT_DRY (1x) are unique -> replace safe')

    print('\n'.join(out))
    print('harness temp dir:', root)


if __name__ == '__main__':
    main('--keep' in sys.argv)
