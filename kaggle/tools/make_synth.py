r"""Option 2 Kaggle kernels (synthetic-spectra neural scorer), both for a 2x T4 session:
  casmi26-synth-sim   : stock GLACIER spectra of 446,533 COCONUT structures, one process per GPU (analysis/synth/sim_glacier.py)
  casmi26-synth-train : the public scorer recipe on train.parquet + those spectra (GPU 0) and without them (GPU 1, control)
                        (analysis/synth/kaggle_train.py); input = the synth-sim output
Each script embeds its helper source, so the kernel is one file. Also writes .ipynb copies to work/synth_notebooks/.

python kaggle/tools/make_synth.py [--owner ditygr] [--push sim|train]
"""
import argparse
import json
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SIM = r'''# casmi26-synth-sim: GLACIER synthetic MS/MS for the neural scorer ("MIST 4M-aug" recipe, arXiv 2606.19624).
# Stock GLACIER (MassSpecGym-trained, no NIST) predicts [M+H]+ and [M+Na]+ at CE 20/40/60 for COCONUT structures
# (150-1200 Da, unique InChIKey14), one process per GPU. Output: /kaggle/working/synth/part_*.parquet (input of
# casmi26-synth-train). Parts are written atomically; the 11 h budget stops new parts before the 12 h session limit.
import glob, os, subprocess, sys, time
T0 = time.time()
HOURS = float(os.environ.get('SYNTH_HOURS', '10.5'))
LIMIT = int(os.environ.get('SYNTH_LIMIT', '0'))          # >0: quick test on that many molecules
W = '/kaggle/working'
os.makedirs(f'{W}/code', exist_ok=True)
open(f'{W}/code/sim_glacier.py', 'w').write(@SIM_SRC@)
gl = sorted(glob.glob('/kaggle/input/**/gl_runner.py', recursive=True), key=len)
assert gl, 'attach ahmedberatozer/casmi26-glacier'
assert glob.glob('/kaggle/input/**/casmi26-iceberg/**/wheels', recursive=True), 'attach ahmedberatozer/casmi26-iceberg (wheels)'
co = sorted(glob.glob('/kaggle/input/**/coconut_casmi26_keys.parquet', recursive=True))
assert co, 'attach yangkuangou/coconut-2026-10-casmi26-keys'
import pandas as pd, torch
print('GPUs', torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)
assert torch.cuda.device_count() >= 1, 'no GPU'
m = pd.read_parquet(co[0], columns=['smiles', 'official_key14', 'exact_mass'])
m = m[(m.exact_mass >= 150) & (m.exact_mass <= 1200)].drop_duplicates('official_key14').sample(frac=1, random_state=0)
m.to_parquet(f'{W}/mols.parquet', index=False)
print('molecules', len(m), flush=True)
pkg = os.path.dirname(gl[0]); site = f'{W}/ice_site'
base = [sys.executable, f'{W}/code/sim_glacier.py', '--mols', f'{W}/mols.parquet', '--out', f'{W}/synth', '--pkg', pkg,
        '--site', site, '--device', 'cuda', '--bs', '128', '--chunk', '5000'] + (['--limit', str(LIMIT)] if LIMIT else []) \
       + @SIMARGS@
subprocess.run(base + ['--setup-only'], check=True)
n = max(1, torch.cuda.device_count())
S0, ST = @SHARD0@, @SHARDS@                              # this kernel takes shards S0 .. S0+n-1 of ST (several kernels)
procs = [subprocess.Popen(base + ['--shard', f'{S0 + k}/{ST or n}', '--hours', str(HOURS - (time.time() - T0) / 3600)],
                          env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(k)}, stdout=open(f'{W}/sim_{k}.log', 'w'),
                          stderr=subprocess.STDOUT) for k in range(n)]
while any(p.poll() is None for p in procs):
    time.sleep(300)
    for k in range(n):
        tail = [l for l in open(f'{W}/sim_{k}.log').read().splitlines() if 'part ' in l][-1:]
        print(f'[{time.time() - T0:6.0f}s] gpu{k}', tail, flush=True)
for k, p in enumerate(procs):
    print(f'gpu{k} exit {p.returncode} |', open(f'{W}/sim_{k}.log').read().splitlines()[-1], flush=True)
import shutil
shutil.rmtree(site, ignore_errors=True); shutil.rmtree(f'{W}/code', ignore_errors=True)
parts = sorted(glob.glob(f'{W}/synth/part_*.parquet'))
rows = sum(pd.read_parquet(f, columns=['adduct']).shape[0] for f in parts)
print(f'SYNTH_SIM_DONE parts {len(parts)} spectra {rows} in {time.time() - T0:.0f}s', flush=True)
assert all(p.returncode == 0 for p in procs), 'a GPU process failed: see sim_*.log'
'''

TRAIN = r'''# casmi26-synth-train: the public scorer recipe (bgunshui/casmi26-scorer-train-public) with the GLACIER synthetic
# spectra of casmi26-synth-sim as extra training data (GPU 0), and the same recipe without them (GPU 1, control).
# Output: /kaggle/working/out_ssynth/ and out_scontrol/ (best_validation_model.pt, final_model.pt, config, logs).
# Judge offline on the leak-free natural-product bench (analysis/r1bench, bench_np / bench_npc) before any submission.
import glob, os, subprocess, sys, time
T0 = time.time()
W = '/kaggle/working'
open(f'{W}/kaggle_train.py', 'w').write(@TRAIN_SRC@)
try:
    from rdkit import rdBase; ok = rdBase.rdkitVersion == '2026.03.3'
except ImportError:
    ok = False
if not ok:
    tag = f'cp{sys.version_info[0]}{sys.version_info[1]}'
    wh = sorted(w for w in glob.glob('/kaggle/input/**/rdkit-2026.3.3-*.whl', recursive=True) if tag in w)
    assert wh, f'attach vedrinjeliazkov/casmi26-scorer-wheels-1028 ({tag} wheel)'
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', wh[0]], check=True)
import torch
n = torch.cuda.device_count()
print('GPUs', n, flush=True)
assert n >= 1, 'no GPU'
modes = os.environ.get('SYNTH_MODES', 'synth,control').split(',')     # one per GPU: synth | synthA | control
if n == 1 or os.environ.get('SYNTH_SERIAL') == '1':        # one GPU (or RAM trouble): one run after the other
    for md in modes:
        subprocess.run([sys.executable, f'{W}/kaggle_train.py', md], stdout=open(f'{W}/train_{md}.log', 'w'),
                       stderr=subprocess.STDOUT)
else:
    procs = {md: subprocess.Popen([sys.executable, f'{W}/kaggle_train.py', md], env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(k)},
                                  stdout=open(f'{W}/train_{md}.log', 'w'), stderr=subprocess.STDOUT)
             for k, md in enumerate(modes)}
    while any(p.poll() is None for p in procs.values()):
        time.sleep(600)
        for md in modes:
            last = [l for l in open(f'{W}/train_{md}.log').read().splitlines() if 'HOLDOUT' in l or 'REFIT' in l or 'PREP' in l][-1:]
            print(f'[{time.time() - T0:6.0f}s] {md}', [x[:200] for x in last], flush=True)
for md in modes:
    print(md, '|', open(f'{W}/train_{md}.log').read().splitlines()[-1][:300], flush=True)
print(f'SYNTH_TRAIN_DONE {time.time() - T0:.0f}s', flush=True)
'''

IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461'


def nb(src, title):
    return dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(name='python3', display_name='Python 3', language='python')),
                cells=[dict(cell_type='markdown', id='head', metadata={}, source=[f'# {title}\n']),
                       dict(cell_type='code', id='main', metadata={}, execution_count=None, outputs=[],
                            source=src.splitlines(keepends=True))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--owner', default='ditygr')
    ap.add_argument('--push', help="'sim1'..'simN' or 'train'")
    ap.add_argument('--sims', type=int, default=1, help='number of sim kernels (2x T4 sessions run at once); kernel k takes '
                    'shards 2k, 2k+1 of 2N; synth-train reads every sim output')
    a = ap.parse_args()
    src = repr(open(f'{ROOT}/analysis/synth/sim_glacier.py', encoding='utf-8').read())
    tr = TRAIN.replace('@TRAIN_SRC@', repr(open(f'{ROOT}/analysis/synth/kaggle_train.py', encoding='utf-8').read()))
    sim_ds = ['ahmedberatozer/casmi26-glacier', 'ahmedberatozer/casmi26-iceberg', 'yangkuangou/coconut-2026-10-casmi26-keys']
    kernels, sims = {}, []
    for k in range(a.sims):
        name = 'synth-sim' if a.sims == 1 else f'synth-sim{k + 1}'
        kernels[f'sim{k + 1}'] = (name, SIM.replace('@SIM_SRC@', src).replace('@SHARD0@', str(2 * k))
                                  .replace('@SHARDS@', str(2 * a.sims) if a.sims > 1 else '0').replace('@SIMARGS@', '[]'),
                                  sim_ds, [], [])
        sims.append(f'{a.owner}/casmi26-{name}')
    train_ds = ['sanpier/casmi-spectrum-model-v1', 'vedrinjeliazkov/casmi26-scorer-wheels-1028']
    comp = ['enveda-CASMI26-molecule-id-mass-spectra']
    kernels['train'] = ('synth-train', tr, train_ds, sims, comp)
    # train2 (2026-11-05): the overnight full-a/full-b spectra (sim done, training never started: prepare.py took 7+ h on
    # one core) uploaded as dataset <owner>/casmi26-synth-parts = A/synth/*, B/synth/*, struct_cache.parquet.
    # GPU 0: synth = A+B (CE 20/40/60 + 15/25/35/50/70), GPU 1: synthA = A only; control was done in full-a.
    head2 = ("import os\nos.environ.update(SYNTH_MODES='synth,synthA', HOLDOUT_HOURS='5.0', REFIT='1', REFIT_HOURS='4.5')\n")
    kernels['train2'] = ('synth-train2', head2 + tr, train_ds + [f'{a.owner}/casmi26-synth-parts'], [], comp)
    # one-session jobs (overnight, no hand-off): spectra on both GPUs for SIM_H hours, then synth (GPU 0) + control (GPU 1)
    # trained on the holdout stage only (REFIT=0: best_validation_model.pt is what the bench judges; refit later if it wins)
    for key, ces, sim_h, hold_h in (('full-a', '20,40,60', 4.5, 5.0), ('full-b', '15,25,35,50,70', 5.0, 4.5)):
        head = (f"import os\nos.environ.update(SYNTH_HOURS='{sim_h}', REFIT='0', HOLDOUT_HOURS='{hold_h}')\n"
                f"# {key}: GLACIER at CE {ces}, [M+H]+ and [M+Na]+, sim budget {sim_h} h, holdout training {hold_h} h\n")
        body = SIM.replace('@SIM_SRC@', src).replace('@SHARD0@', '0').replace('@SHARDS@', '0') \
                  .replace('@SIMARGS@', repr(['--ces', ces]))
        body = body.replace("assert all(p.returncode == 0 for p in procs), 'a GPU process failed: see sim_*.log'",
                            "print('sim exit codes', [p.returncode for p in procs], flush=True)   # train on what exists")
        kernels[key] = (f'synth-{key}', head + body + '\n' + tr, sim_ds + train_ds, [], comp)
    os.makedirs(f'{ROOT}/work/synth_notebooks', exist_ok=True)
    for key, (name, src, ds, ks, comp) in kernels.items():
        compile(src, name, 'exec')
        out = f'{ROOT}/kaggle/{name}'; slug = f'casmi26-{name}'
        os.makedirs(out, exist_ok=True)
        open(f'{out}/{slug}.py', 'w', encoding='utf-8', newline='\n').write(src)
        json.dump(dict(id=f'{a.owner}/{slug}', title=slug.replace('-', ' '), code_file=f'{slug}.py', language='python',
                       kernel_type='script', is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=False,
                       dataset_sources=ds, kernel_sources=ks, competition_sources=comp, model_sources=[],
                       docker_image=IMAGE, machine_shape='NvidiaTeslaT4X2'),
                  open(f'{out}/kernel-metadata.json', 'w'), indent=2)
        json.dump(nb(src, slug), open(f'{ROOT}/work/synth_notebooks/{slug}.ipynb', 'w', encoding='utf-8'), indent=1)
        print('built', out, '| inputs', ds + ks + comp)
    if a.push:
        r = subprocess.run(['kaggle', 'kernels', 'push', '-p', f'{ROOT}/kaggle/{kernels[a.push][0]}'], capture_output=True,
                           text=True, env=dict(os.environ, PYTHONUTF8='1'))
        print(r.stdout[-400:], r.stderr[-400:])


if __name__ == '__main__':
    main()
