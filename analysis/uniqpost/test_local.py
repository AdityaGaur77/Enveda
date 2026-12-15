"""Local test of the built uniqpost cell on copies of the npl05c commit-run outputs (analysis/uniqpost/work).
usage: py -3.14 -X utf8 analysis/uniqpost/test_local.py      (rdkit lives in the 3.14 user site)
Runs (1) commit mode on the real post-VT lists, (2) rerun mode on them, (3) rerun mode on a planted duplicate:
two molecules get the same train structure (with reference spectra) at rank 1."""
import json, re, shutil, sys
from pathlib import Path

H = Path(__file__).resolve().parent; R = H.parents[1]
nb = json.load(open(R / 'kaggle/vt509-nist-uniqpost/casmi26-vt509-nist-uniqpost.ipynb', encoding='utf8'))
cs = [''.join(c['source']) for c in nb['cells']]
wrapped = next(s for s in cs if s.startswith("_SRC_UNIQ = r'''"))
cell = cs[-1]
assert cell.startswith('# ===== ditygr: UNIQPOST')
g0 = {}
exec(wrapped.split("\nexec(compile")[0], g0)           # defines _SRC_UNIQ only
DATA = R / 'data'


def case(name, rerun, mutate=None):
    w = H / 'runs' / name
    shutil.rmtree(w, ignore_errors=True); w.mkdir(parents=True)
    for f in ('submission.csv', 'submission_before_vt.csv', 'submission_pre_uniq.csv'):
        if (H / 'work' / f).exists():
            shutil.copy(H / 'work' / f, w / f)
    for f in ('submission_pre_uniq.csv', 'uniq_audit.json'):   # first-run files (absent in the fast commit): sentinels that must survive
        (w / f).write_text('first-run ' + f)
    if mutate:
        mutate(w)
    before = (w / 'submission.csv').read_bytes()
    g = dict(_SRC_UNIQ=g0['_SRC_UNIQ'], ROOT=w, INPUT=DATA, COMP=DATA, IS_RERUN=rerun, PIPELINE_DONE=rerun)
    exec(compile(cell, '<uniqpost>', 'exec'), g)
    a = g['_uqp_audit']; changed = (w / 'submission.csv').read_bytes() != before
    assert rerun or not changed, 'commit run touched submission.csv'
    assert (w / 'uniqpost_audit.json').exists()
    print(name, '-> submission changed:', changed, flush=True)
    return a, w


if 'planted' not in sys.argv: case('commit', False)
if 'planted' not in sys.argv: case('rerun', True)


def plant(w):
    """Molecule A gets the train structure that matches its spectra best (UNIQ's own cosine); B (another [M+H]+
    molecule) gets the same structure at rank 1. Expected: A keeps it, B swaps ranks 1 and 2."""
    import time, pandas as pd, pyarrow.parquet as pq
    ns = {}; exec(g0['_SRC_UNIQ'], ns)
    tr = pq.read_table(DATA / 'train.parquet', columns=['inchikey14', 'normalized_smiles', 'adduct', 'precursor_mz']).to_pandas()
    tr = tr[tr.adduct == '[M+H]+']
    te = pd.read_parquet(DATA / 'test.parquet', columns=['molecule_id', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'])
    te = te[te.adduct == '[M+H]+']
    sub = pd.read_csv(w / 'submission.csv', dtype=str)
    q = ns['_uniq_queries'](te, set(te.molecule_id))
    for a_id, pm in te.groupby('molecule_id').precursor_mz.median().items():
        near = tr[(tr.precursor_mz - pm).abs() < 0.005].drop_duplicates('inchikey14').head(20)
        if near.empty:
            continue
        refs = ns['_uniq_references'](DATA / 'train.parquet', set(near.inchikey14), {'[M+H]+'}, 48, time.monotonic() + 600)
        ev = {k: ns['_uniq_evidence'](q.get(a_id, {}), r, 4, time.monotonic() + 60) for k, r in refs.items()}
        if ev and max(ev.values()) >= 0.8:
            k = max(ev, key=ev.get); smi = near[near.inchikey14 == k].normalized_smiles.iloc[0]; break
    b_id = next(m for m in sub.molecule_id if m in q and m != a_id)
    for m in (a_id, b_id):
        i = sub.index[sub.molecule_id == m][0]
        sub.loc[i, 'smiles'] = smi + ';' + sub.loc[i, 'smiles'].split(';', 1)[1]
    sub.to_csv(w / 'submission.csv', index=False, lineterminator=chr(10))
    print('planted', smi, 'e(A)=%.3f' % ev[k], 'at rank 1 of A', a_id, 'and B', b_id, flush=True)
    plant.ids = (a_id, b_id, smi)


a, w = case('planted', True, plant)
assert a['status'] == 'applied', a
import pandas as pd
out = dict(pd.read_csv(w / 'submission.csv', dtype=str).values)
A, B, X = plant.ids
assert out[A].split(';')[0] == X and out[B].split(';')[1] == X, (out[A][:80], out[B][:80])
assert (w / 'submission_pre_uniqpost.csv').exists() and all((w / f).read_text() == 'first-run ' + f for f in ('submission_pre_uniq.csv', 'uniq_audit.json'))
print('OK')
