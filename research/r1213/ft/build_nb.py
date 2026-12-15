"""Build research/r1213/ft/casmi26-ft-v11tnp.ipynb (Kaggle, T4x2) from ft_prep.py, v11_tnp_ft.py, ft_pick.py, hold_keys.txt.
python research/r1213/ft/build_nb.py"""
import json
from pathlib import Path

H = Path(__file__).resolve().parent
EPOCHS, ANCH, LR, BS = 8, 36000, 5e-5, 24

files = {n: (H / n).read_text(encoding="utf-8") for n in ("ft_prep.py", "v11_tnp_ft.py", "ft_pick.py", "hold_keys.txt")}

c_md = """# CASMI26 V11-TNP: timsTOF natural-product fine-tune of the jnliang V11 IsomerCross scorer
Phase 0: rebuild jnliang's training data from train.parquet with their own prep scripts. Phase 1: two recipes (A reweight,
B reweight + is_tims flag-up on NP-library spectra) fine-tune `best_validation_v11` on CV-train (TimNP-CV-500, enveda-np-examples,
r5/r8 keys held out), eval each epoch on TimNP-CV val slates (select half / report half). Phase 2: the picked recipe fine-tunes
`final_v11` on all train mids up to the picked epoch. Output: /kaggle/working/v11tnp/{best_validation_v11tnp.pt, final_v11tnp.pt, pick.json}."""

c_setup = r'''import os, sys, glob, subprocess, time, json, shutil
from pathlib import Path
T0 = time.time(); BUDGET = 8.6 * 3600
EPOCHS, ANCH, LR, BS = %d, %d, %r, %d
def find(pat):
    return sorted(glob.glob('/kaggle/input/**/' + pat, recursive=True))
try:
    import rdkit
except ImportError:
    whl = [w for w in find('rdkit-*.whl') if 'cp%%d%%d' %% sys.version_info[:2] in w]
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--no-index', whl[0]], check=True)
import rdkit, torch
TRAIN = [p for p in find('train.parquet') if 'enveda' in p.lower()][0]
CODE = Path(find('train_v11_isomer_crossphys.py')[0]).parent
POOL = [p for p in find('pool_meta.parquet') if 'casmi26-v2-pool' in p][0]
MAN = find('spectrum_split_manifest.parquet')[0]
V11 = Path(find('best_validation_v11_isomercross.pt')[0]).parent
assert (V11 / 'final_v11_isomercross.pt').exists()
NGPU = torch.cuda.device_count()
print('rdkit', rdkit.__version__, 'torch', torch.__version__, 'gpus', [torch.cuda.get_device_name(i) for i in range(NGPU)], 'cpus', os.cpu_count())
print(dict(TRAIN=TRAIN, CODE=str(CODE), POOL=POOL, MAN=MAN, V11=str(V11)))
assert NGPU >= 1, 'no cuda: check docker_image / machine_shape'
W = Path('/kaggle/working'); FT = W / 'ft_code'; DATA = Path('/tmp/v2data'); PREP = Path('/tmp/ftprep'); RUN = Path('/tmp/ftrun'); OUT = W / 'v11tnp'
for d in (FT, RUN, OUT): d.mkdir(parents=True, exist_ok=True)
def run(cmd, log, env=None):
    t = time.time(); cmd = [str(c) for c in cmd]; print('$', ' '.join(cmd), flush=True)
    with open(log, 'w') as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    print(open(log).read()[-2500:]); print(f'-> rc {r.returncode} in {time.time()-t:.0f}s (total {(time.time()-T0)/3600:.2f} h)', flush=True)
    assert r.returncode == 0, log
''' % (EPOCHS, ANCH, LR, BS)

c_files = "FILES = %r\nfor n, s in FILES.items():\n    (FT / n).write_text(s)\nprint(sorted(p.name for p in FT.iterdir()))\n" % files

c_prep = r'''NW = os.cpu_count() or 4
run([sys.executable, CODE / 'prep_scorer_v2_data.py', '--train', TRAIN, '--pool', POOL, '--v80-manifest', MAN, '--out', DATA, '--workers', NW], W / 'log_prep1.txt')
run([sys.executable, CODE / 'prep_mol_graphs.py', '--data', DATA, '--workers', NW], W / 'log_prep2.txt')
run([sys.executable, CODE / 'build_timnp_cv500.py', '--data', DATA, '--train', TRAIN, '--eval-out', '/tmp/timnp'], W / 'log_prep3.txt')
run([sys.executable, FT / 'ft_prep.py', '--code', CODE, '--data', DATA, '--train', TRAIN, '--hold', FT / 'hold_keys.txt', '--out', PREP, '--workers', NW], W / 'log_prep4.txt')
'''

c_p1 = r'''COMMON = ['--code', CODE, '--data', DATA, '--prep', PREP, '--epochs', EPOCHS, '--anchors', ANCH, '--bs', BS, '--lr', LR, '--workers', 1]
DL1 = time.time() + 0.5 * (BUDGET - (time.time() - T0)) - 600   # cv arms get half of what is left, the full arm the rest
procs = []
for gpu, r in ((0, 'A'), (1 % max(NGPU, 1), 'B')):
    f = open(W / f'log_cv{r}.txt', 'w')
    cmd = [sys.executable, FT / 'v11_tnp_ft.py', *COMMON, '--init', V11 / 'best_validation_v11_isomercross.pt', '--arm', 'cv',
           '--recipe', r, '--out', RUN / f'cv{r}', '--deadline', DL1]
    procs.append((r, subprocess.Popen([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))), f))
while any(p.poll() is None for _, p, _ in procs):
    time.sleep(300)
    for r, _, _ in procs:
        ln = [l for l in open(W / f'log_cv{r}.txt').read().splitlines() if '[tnp' in l]
        print(f'cv{r}:', ln[-1][:400] if ln else '-', flush=True)
for r, p, f in procs:
    f.close(); print(r, 'rc', p.returncode); print(open(W / f'log_cv{r}.txt').read()[-3000:])
print(f'phase 1 done at {(time.time()-T0)/3600:.2f} h', flush=True)
'''

c_p2 = r'''sys.path.insert(0, str(FT)); from ft_pick import pick
P = pick(PREP, {r: RUN / f'cv{r}' for r in 'AB' if (RUN / f'cv{r}' / 'eval_ep0.npz').exists()})
print(json.dumps(P, indent=1))
for r in 'AB':
    for f in (RUN / f'cv{r}').glob('eval_*.npz'):
        shutil.copy(f, OUT / f'cv{r}_{f.name}')
shutil.copy(PREP / 'slates.npz', OUT / 'slates.npz')
if P['epoch'] > 0:
    r, e = P['recipe'], P['epoch']
    shutil.copy(RUN / f'cv{r}' / f'ep{e}.pt', OUT / 'best_validation_v11tnp.pt')
    if P['sel_gain'] > 0:
        cmd = [sys.executable, FT / 'v11_tnp_ft.py', *COMMON, '--init', V11 / 'final_v11_isomercross.pt', '--arm', 'full', '--recipe', r,
               '--out', RUN / 'full', '--stop_after', e, '--deadline', T0 + BUDGET]
        try:
            run(cmd, W / 'log_full.txt', env=dict(os.environ, CUDA_VISIBLE_DEVICES='0'))
        except AssertionError as ex:
            print('full arm failed', ex)
        eps = sorted((RUN / 'full').glob('ep*.pt'), key=lambda p: int(p.stem[2:]))
        if eps:
            shutil.copy(eps[-1], OUT / 'final_v11tnp.pt'); P['full_epoch'] = int(eps[-1].stem[2:])
import v11_isomer_crossphys_kit as kit11
for f in sorted(OUT.glob('*_v11tnp.pt')):
    ck = torch.load(f, map_location='cpu', weights_only=False)
    kit11.V11MultiSpecIsomerCrossPhys(ck['cfg']).load_state_dict(ck['state_dict'], strict=True)
    print('[VERIFY]', f.name, 'strict OK', ck['epoch'], ck.get('ft'))
P['hours'] = round((time.time() - T0) / 3600, 2)
json.dump(P, open(OUT / 'pick.json', 'w'), indent=1)
print('[PICK]', json.dumps({k: P.get(k) for k in ('go', 'recipe', 'epoch', 'full_epoch', 'sel_gain', 'rep_gain', 'rep_ci90', 'rank1_rep', 'hours')}))
'''
c_p2 = c_p2.replace("import v11_isomer_crossphys_kit as kit11", "sys.path.insert(0, str(CODE)); import train_v11_isomer_crossphys as _T; kit11 = _T.kit11  # same import route as v11_tnp_ft.py (ran on GPU v1)")


def cell(src, kind="code"):
    c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


nb = {"cells": [cell(c_md, "markdown"), cell(c_setup), cell(c_files), cell(c_prep), cell(c_p1), cell(c_p2)],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
p = H / "casmi26-ft-v11tnp.ipynb"
p.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(p, p.stat().st_size, "bytes")
assert p.stat().st_size < 1_000_000
