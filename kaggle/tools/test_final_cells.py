"""Check kaggle/nb_src/v50: metric_identity == official metric; METRIC_FUSE / METRIC_TAIL off == v49; on behave."""
import os, sys, json, time, tempfile, random, ast, glob
import numpy as np, pandas as pd, pyarrow.parquet as pq

ROOT = r'C:\Users\adity\Downloads\Enveda'
NB = os.path.join(ROOT, 'kaggle', 'nb_src')
sys.path.insert(0, os.path.join(ROOT, 'ext', 'ahmedberatozer__casmi26-glacier'))
sys.path.insert(0, os.path.join(ROOT, 'ext', 'ahmedberatozer__casmi26-iceberg'))
import gl_fuse, fuse as ice_fuse
import rdkit
print('local rdkit', rdkit.__version__)

for f in glob.glob(os.path.join(NB, 'v54', 'c*.py')):
    ast.parse(open(f, encoding='utf-8').read())
print('v50 cells parse')

# 1. official metric canonicalisation vs v50 metric_identity on real training SMILES
ms = '\n'.join(''.join(c['source']) for c in json.load(open(glob.glob(os.path.join(ROOT, 'ref_notebooks', 'metric_now', '*.ipynb'))[0], encoding='utf-8'))['cells'])
off = {}
mod = ast.parse(ms)
src_fn = '\n'.join(ast.get_source_segment(ms, n) for n in mod.body if isinstance(n, ast.FunctionDef) and n.name in ('canonicalize_smiles_to_ik14', 'heavy_atom_composition'))
exec('from rdkit import Chem\nfrom rdkit.Chem.MolStandardize import rdMolStandardize\n'
     '_tautomer_canonicalizer = rdMolStandardize.TautomerEnumerator()\n' + src_fn, off)
g19 = {}
c19 = open(os.path.join(NB, 'v54', 'c19.py'), encoding='utf-8').read()
a = c19.index('from rdkit.Chem.rdMolDescriptors'); b = c19.index('FUSION_OVERFLOW = {}')
exec(c19[a:b], g19)
sys.path.insert(0, os.path.join(ROOT, 'ext', 'ahmedberatozer__casmi26-v4b-models', 'code'))
from casmi import chem as cchem
t = pq.ParquetFile(os.path.join(ROOT, 'data', 'train.parquet')).read_row_group(0, columns=['normalized_smiles']).column(0).to_pylist()
smis = list(dict.fromkeys(s for s in t if isinstance(s, str)))[:3000]
n_diff_old = 0
for s in smis:
    k_off = off['canonicalize_smiles_to_ik14'](s)
    mi = g19['metric_identity'](s)
    assert (mi[0] if mi else None) == k_off, s
    if k_off is not None:
        assert mi[1] == off['heavy_atom_composition'](s)
        n_diff_old += int(cchem.score_key(s) != k_off)
print(f'metric_identity == official on {len(smis)} train SMILES; old score_key differs on {n_diff_old}')
print('regression pair', g19['metric_identity']('C=C(C)C1CCC2CCC(=O)C=C2C1')[0], g19['metric_identity']('C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1')[0],
      '| old keys', cchem.score_key('C=C(C)C1CCC2CCC(=O)C=C2C1'), cchem.score_key('C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1'))

# 2./3. c19 + c19d on fake lists (real SMILES so formulas and identities are real)
C4 = ['CCCCO', 'CCC(C)O', 'CC(C)CO', 'CC(C)(C)O', 'CCOCC', 'CCCOC', 'CC(C)OC']
C5 = ['CCCCCO', 'CCCC(C)O', 'CCC(C)CO', 'CC(C)CCO', 'CCOCCC', 'CCCCOC', 'CCC(O)CC', 'CC(C)C(C)O']
C6 = ['CCCCCCO', 'CCCCC(C)O', 'CCCC(C)CO', 'CCC(C)CCO', 'CCOCCCC', 'CCCCCOC', 'CC(C)CCCO', 'CCC(C)(C)CO']
ALL = C4 + C5 + C6
STEREO = {'CCC(C)O': 'CC[C@H](C)O', 'CCC(C)CO': 'CC[C@@H](C)CO', 'CCCC(C)O': 'CCC[C@@H](C)O'}   # same metric identity


class Chem:
    @staticmethod
    def score_key(s):
        return cchem.score_key(s)


def make_world(seed):
    rng = random.Random(seed)
    mids = [f'm{i}' for i in range(30)]
    v4, ENG, BASE, GL, TAIL, PC = {}, {}, {}, {}, {}, {}
    for m in mids:
        a = rng.sample(ALL, 14); b = rng.sample(ALL, 12)
        if rng.random() < 0.5:                                        # engine 2 writes a stereo form of a v-list structure
            b = [STEREO.get(x, x) for x in b]
        if rng.random() < 0.3:
            a = a + [STEREO[x] for x in a[:3] if x in STEREO]          # metric duplicates inside the v list
        v4[m] = a
        ENG[m] = dict(smiles=b, keys=[cchem.score_key(x) for x in b])
        BASE[m] = (a, [cchem.score_key(x) for x in a], rng.choice([0.2, 0.5, 0.95]))
        GL[m] = {x: rng.random() for x in set(a) | set(b) if rng.random() < 0.9}
        TAIL[m] = rng.sample(ALL, 10)
        PC[m] = dict(pc=rng.sample(ALL, 5))
    v4['m0'] = v4['m0'][:3]; ENG['m0'] = dict(smiles=ENG['m0']['smiles'][:4], keys=ENG['m0']['keys'][:4])
    return mids, v4, ENG, BASE, GL, TAIL, PC


def run(version, cfg_over, seed=1):
    d = tempfile.mkdtemp(); os.chdir(d)
    mids, v4, ENG, BASE, GL, TAIL, PC = make_world(seed)
    pd.DataFrame({'molecule_id': mids, 'smiles': [';'.join(v4[m]) for m in mids]}).to_csv('submission.csv', index=False)
    CFG = dict(ALPHA=0.6, KRR=3.0, FINAL_POP_LAM=0.0, ENG_SEEDS=2, ENG_N_ANALOG=200, ADDUCT_RECON=0, SHIELD_LIB=0,
               SHIELD_CONS=0, ALPHA_LOW=0.0, ALPHA_LOW_TAU=0.70, DIVERSIFY=0, BACKFILL=0, FUSE_MODE='z',
               METRIC_FUSE=0, METRIC_TAIL=0, FUSE_N=40, ICE_NOGL=0, FRAG_GAP_LAM=0.0, GL_NOMH=0, CONS_BACKFILL=0, GL_ALLCAND=0, GL_XFORM_LAM=0.0, FRAG_ALL_LAM=0.0)
    CFG.update(cfg_over)
    g = dict(CFG=CFG, ENG=ENG, BASE=BASE, ICE_SCORES={m: {x: None for x in GL[m]} for m in mids}, BASE_TAIL=TAIL, PC=PC,
             np=np, pd=pd, os=os, time=time, T0=time.time(), chem=Chem, LIB_TAU=0.9, FUSE_MODE='z', IS_RERUN=False,
             ICE_LAM=1.0, GL_LAM=1.0, gl_fuse=gl_fuse, ice_fuse=ice_fuse, VEND_W=[0, 0, 0, 0])
    g['gl_of'] = lambda m: GL.get(str(m), {})
    exec(open(os.path.join(NB, version, 'c14b.py'), encoding='utf-8').read(), g)
    exec(open(os.path.join(NB, version, 'c19.py'), encoding='utf-8').read(), g)
    if os.path.exists(os.path.join(NB, version, 'c19d.py')):
        exec(open(os.path.join(NB, version, 'c19d.py'), encoding='utf-8').read(), g)
    sub = pd.read_csv('submission.csv')
    return {m: s.split(';') for m, s in zip(sub.molecule_id, sub.smiles)}, g


mi = g19['metric_identity']
a, _ = run('v49', {}); b, _ = run('v50', {})
assert a == b
print('v50 defaults == v49: OK')

base, _ = run('v50', {})
dups = sum(len(v) - len({mi(x) for x in v}) for v in base.values())
print('metric duplicates in the default final lists:', dups)

mf, _ = run('v50', {'METRIC_FUSE': 1})
assert all(len(v) == len({mi(x) for x in v}) for v in mf.values()), 'METRIC_FUSE leaves metric duplicates'
print('METRIC_FUSE: no metric duplicates; changed lists', sum(mf[m] != base[m] for m in base),
      '| changed top-1', sum(mf[m][0] != base[m][0] for m in base))

mt, g = run('v50', {'METRIC_TAIL': 1})
for m in base:
    o = {}
    for i, s in enumerate(base[m], 1):
        o.setdefault(mi(s), i)
    n = {}
    for i, s in enumerate(mt[m], 1):
        n.setdefault(mi(s), i)
    assert all(k in n and n[k] <= r for k, r in o.items()), m
    assert len(mt[m]) == len({mi(x) for x in mt[m]}) and len(mt[m]) <= 25
print('METRIC_TAIL: monotone, no duplicates; lists now 25 long:', sum(len(v) == 25 for v in mt.values()), 'of', len(mt))

both, _ = run('v50', {'METRIC_FUSE': 1, 'METRIC_TAIL': 1})
assert all(len(v) == len({mi(x) for x in v}) for v in both.values())
print('both on: OK')
print('ALL OK')




# v54 checks
M_ = {'METRIC_FUSE': 1, 'METRIC_TAIL': 1}
a, _ = run('v53', M_); b, _ = run('v54', M_)
assert a == b
print('v54 defaults == v53: OK')
rows = []
for m in [f'm{i}' for i in range(30)]:
    for k in range(2):
        rows.append(dict(molecule_id=m, ms2_mzs=np.array([41.04, 43.05, 57.07, 59.05, 73.06]), ms2_normalized_intensities=np.array([0.3, 1.0, 0.5, 0.4, 0.2]),
                         adduct='[M+H]+', precursor_mz=75.08, ionization_mode='positive'))
TE = pd.DataFrame(rows)
def run2(cfg_over, seed=1):
    d = tempfile.mkdtemp(); os.chdir(d)
    mids, v4, ENG, BASE, GL, TAIL, PC = make_world(seed)
    pd.DataFrame({'molecule_id': mids, 'smiles': [';'.join(v4[m]) for m in mids]}).to_csv('submission.csv', index=False)
    CFG = dict(ALPHA=0.6, KRR=3.0, FINAL_POP_LAM=0.0, ENG_SEEDS=2, ENG_N_ANALOG=200, ADDUCT_RECON=0, SHIELD_LIB=0,
               SHIELD_CONS=0, ALPHA_LOW=0.0, ALPHA_LOW_TAU=0.70, DIVERSIFY=0, BACKFILL=0, FUSE_MODE='z',
               METRIC_FUSE=1, METRIC_TAIL=1, FUSE_N=40, ICE_NOGL=0, FRAG_GAP_LAM=0.0, GL_NOMH=0, CONS_BACKFILL=0,
               GL_ALLCAND=0, GL_XFORM_LAM=0.0, FRAG_ALL_LAM=0.0)
    CFG.update(cfg_over)
    g = dict(CFG=CFG, ENG=ENG, BASE=BASE, ICE_SCORES={m: {x: None for x in GL[m]} for m in mids}, BASE_TAIL=TAIL, PC=PC,
             np=np, pd=pd, os=os, sys=sys, time=time, T0=time.time(), chem=Chem, LIB_TAU=0.9, FUSE_MODE='z', IS_RERUN=False,
             ICE_LAM=1.0, GL_LAM=1.0, gl_fuse=gl_fuse, ice_fuse=ice_fuse, VEND_W=[0, 0, 0, 0], te=TE)
    g['gl_of'] = lambda m: GL.get(str(m), {})
    for c in ('c14b.py', 'c15b.py', 'c19.py', 'c19d.py'):
        exec(open(os.path.join(NB, 'v54', c), encoding='utf-8').read(), g)
    sub = pd.read_csv('submission.csv')
    return {m: s.split(';') for m, s in zip(sub.molecule_id, sub.smiles)}
base = run2({})
for over in ({'FRAG_ALL_LAM': 0.3}, {'GL_XFORM_LAM': 0.5}, {'GL_XFORM_LAM': 0.5, 'FRAG_ALL_LAM': 0.3}):
    o = run2(over)
    assert all(len(v) == len({mi(x) for x in v}) and len(v) <= 25 for v in o.values())
    print(over, 'changed lists', sum(o[m] != base[m] for m in base), '| changed top-1', sum(o[m][0] != base[m][0] for m in base))
print('ALL v54 OK')
