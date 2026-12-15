import os
os.environ.update(SYNTH_HOURS='5.0', REFIT='0', HOLDOUT_HOURS='4.5')
# full-b: GLACIER at CE 15,25,35,50,70, [M+H]+ and [M+Na]+, sim budget 5.0 h, holdout training 4.5 h
# casmi26-synth-sim: GLACIER synthetic MS/MS for the neural scorer ("MIST 4M-aug" recipe, arXiv 2606.19624).
# Stock GLACIER (MassSpecGym-trained, no NIST) predicts [M+H]+ and [M+Na]+ at CE 20/40/60 for COCONUT structures
# (150-1200 Da, unique InChIKey14), one process per GPU. Output: /kaggle/working/synth/part_*.parquet (input of
# casmi26-synth-train). Parts are written atomically; the 11 h budget stops new parts before the 12 h session limit.
import glob, os, subprocess, sys, time
T0 = time.time()
HOURS = float(os.environ.get('SYNTH_HOURS', '10.5'))
LIMIT = int(os.environ.get('SYNTH_LIMIT', '0'))          # >0: quick test on that many molecules
W = '/kaggle/working'
os.makedirs(f'{W}/code', exist_ok=True)
open(f'{W}/code/sim_glacier.py', 'w').write('"""Synthetic training spectra for the neural scorer: stock GLACIER (MassSpecGym-trained, no NIST) predicts MS/MS for every\nmolecule of a structure list, at a few adducts x collision energies ("MIST 4M-aug" recipe, arXiv 2606.19624: plain MIST\nHit@1 9.6 -> 40.3 with GLACIER spectra of 3.9M molecules). Output parquet parts have the columns the sanpier kit\'s\nprepare.py reads as cfg[\'external_paths\'] (smiles, ms2_mzs, ms2_normalized_intensities, precursor_mz, adduct,\nionization_mode, collision_energy_ev).\n\npython analysis/synth/sim_glacier.py --mols MOLS.parquet --out DIR [--device cuda] [--limit N]\n  MOLS.parquet: column \'smiles\' (e.g. analysis/synth/make_mols.py output). Resumable: finished parts are skipped.\n  -> DIR/part_00000.parquet, ...   (one row per molecule x adduct x CE that GLACIER predicted)\n"""\nimport argparse\nimport os\nimport sys\nimport tempfile\nimport time\nimport types\n\nimport numpy as np\n\nHERE = os.path.dirname(os.path.abspath(__file__))\nROOT = os.path.dirname(os.path.dirname(HERE))\nSHIFT = {\'[M+H]+\': 1.007276, \'[M+Na]+\': 22.989218}     # GLACIER is trained on positive mode only\nT0 = time.time()\n\n\ndef log(*a):\n    print(f\'[{time.time() - T0:7.0f}s]\', *a, flush=True)\n\n\ndef main():\n    ap = argparse.ArgumentParser()\n    ap.add_argument(\'--mols\', required=True)\n    ap.add_argument(\'--out\', required=True)\n    ap.add_argument(\'--pkg\', default=f\'{ROOT}/ext/ahmedberatozer__casmi26-glacier\', help=\'GLACIER package (gl_runner.py, src, ckpt)\')\n    ap.add_argument(\'--ckpt\', default=None, help=\'default: <pkg>/ckpt/glacier.pt (stock)\')\n    ap.add_argument(\'--instr\', default=\'QTOF\')\n    ap.add_argument(\'--adducts\', default=\'[M+H]+,[M+Na]+\')\n    ap.add_argument(\'--ces\', default=\'20,40,60\')\n    ap.add_argument(\'--device\', default=\'cuda\')\n    ap.add_argument(\'--bs\', type=int, default=64)\n    ap.add_argument(\'--chunk\', type=int, default=5000, help=\'molecules per output part\')\n    ap.add_argument(\'--limit\', type=int, default=0)\n    ap.add_argument(\'--site\', default=\'none\', help="\'none\' = packages already installed; else a dir that gl_runner fills "\n                    \'offline from the casmi26-iceberg wheels (Kaggle)\')\n    ap.add_argument(\'--shard\', default=\'0/1\', help=\'k/n: this process takes parts k, k+n, ... (one process per GPU)\')\n    ap.add_argument(\'--hours\', type=float, default=0, help=\'start no new part after this many hours (0 = no limit)\')\n    ap.add_argument(\'--setup-only\', action=\'store_true\', help=\'install the site and exit (run once before the shards)\')\n    a = ap.parse_args()\n    os.makedirs(a.out, exist_ok=True)\n\n    sys.path.insert(0, a.pkg)\n    import gl_runner as GR\n    GR.setup_env(types.SimpleNamespace(pkg=a.pkg, site=a.site, wheels=None, any_rdkit=True), log)\n    if a.setup_only:\n        log(\'site ready\'); return\n    k, n = (int(x) for x in a.shard.split(\'/\'))\n    import pandas as pd\n    import torch\n    import ms_pred.common.chem_utils as cu\n    cu.user_cache_dir = lambda name, *x, **k: os.path.join(tempfile.gettempdir(), \'ice_ms_pred_cache\', name)\n    from ms_pred.glacier import joint_model as GJM\n    from rdkit import Chem, RDLogger\n    from rdkit.Chem.Descriptors import ExactMolWt\n    RDLogger.DisableLog(\'rdApp.*\')\n\n    c = torch.load(a.ckpt or f\'{a.pkg}/ckpt/glacier.pt\', map_location=\'cpu\', weights_only=True)\n    sd = c[\'state_dict\']\n    hp = {k: v for k, v in dict(c[\'hyper_parameters\']).items() if not str(k).startswith(\'_\')}\n    GR._align_onehot_tables(sd)\n    model = GJM.JointModel(**hp)\n    model.load_state_dict(sd, strict=True)\n    model._predict_prepared = True\n    model = model.eval().to(a.device)\n    P = GR.Predictor(model, a.device, a.bs, log)\n\n    adducts = a.adducts.split(\',\'); ces = [float(x) for x in a.ces.split(\',\')]\n    assert all(x in SHIFT for x in adducts), adducts\n    smis = pd.read_parquet(a.mols, columns=[\'smiles\']).smiles.astype(str).tolist()\n    if a.limit:\n        smis = smis[:a.limit]\n    log(\'molecules\', len(smis), \'| adducts\', adducts, \'| CE\', ces, \'| device\', a.device)\n    n_rows = 0\n    for p0 in range(0, len(smis), a.chunk):\n        f = f\'{a.out}/part_{p0 // a.chunk:05d}.parquet\'\n        if (p0 // a.chunk) % n != k or os.path.exists(f):\n            continue\n        if a.hours and time.time() - T0 > 3600 * a.hours:\n            log(f\'time budget {a.hours} h reached: stopping before part {p0 // a.chunk}\'); break\n        part = [s for s in smis[p0:p0 + a.chunk] if GR.smiles_ok(s)[0]]\n        jobs = {(s, ad, a.instr, ce) for s in part for ad in adducts for ce in ces}\n        with torch.no_grad():\n            P.predict(jobs, float(\'inf\'))\n        rows = []\n        for s in part:\n            m = Chem.MolFromSmiles(s)\n            if m is None:\n                continue\n            mass = ExactMolWt(m)\n            for ad in adducts:\n                for ce in ces:\n                    pr = P.cache.get((s, ad, a.instr, ce))\n                    if pr is None or len(pr[0]) < 3:\n                        continue\n                    mz, it = pr\n                    rows.append(dict(smiles=s, ms2_mzs=mz.astype(np.float32), ms2_normalized_intensities=(it / it.max()).astype(np.float32),\n                                     precursor_mz=mass + SHIFT[ad], adduct=ad, ionization_mode=\'positive\',\n                                     collision_energy_ev=[ce], instrument_type=\'glacier-sim\', spectrum_id=f\'sim:{ad}:{ce:g}:{s}\'))\n        tmp = f + \'.tmp\'\n        pd.DataFrame(rows).to_parquet(tmp, index=False)\n        os.replace(tmp, f)\n        n_rows += len(rows)\n        P.cache.clear(); P.pcache.clear()\n        log(f\'part {p0 // a.chunk} | molecules {p0 + len(part)}/{len(smis)} | spectra {len(rows)} (total {n_rows}) | \'\n            f\'fail {P.n_fail}/{P.n_pred}\')\n    log(\'done\', n_rows, \'spectra\')\n\n\nif __name__ == \'__main__\':\n    main()\n')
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
       + ['--ces', '15,25,35,50,70']
subprocess.run(base + ['--setup-only'], check=True)
n = max(1, torch.cuda.device_count())
S0, ST = 0, 0                              # this kernel takes shards S0 .. S0+n-1 of ST (several kernels)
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
print('sim exit codes', [p.returncode for p in procs], flush=True)   # train on what exists

# casmi26-synth-train: the public scorer recipe (bgunshui/casmi26-scorer-train-public) with the GLACIER synthetic
# spectra of casmi26-synth-sim as extra training data (GPU 0), and the same recipe without them (GPU 1, control).
# Output: /kaggle/working/out_ssynth/ and out_scontrol/ (best_validation_model.pt, final_model.pt, config, logs).
# Judge offline on the leak-free natural-product bench (analysis/r1bench, bench_np / bench_npc) before any submission.
import glob, os, subprocess, sys, time
T0 = time.time()
W = '/kaggle/working'
open(f'{W}/kaggle_train.py', 'w').write('"""One training run of the public scorer recipe (bgunshui/casmi26-scorer-train-public: sanpier kit, 80 epochs; budgets\n4 h + 4.5 h here so the run fits a 12 h session) on Kaggle, with or without the GLACIER synthetic spectra of casmi26-synth-sim. Run by casmi26-synth-train, one\nprocess per GPU:  python kaggle_train.py synth|control\nThe kit seed 20261023 is kept, so the 10% holdout is sanpier\'s molecules.parquet \'validation\' split (= our bench_np\nholdout; asserted below) and prepare.py drops every synthetic spectrum of a holdout molecule from training.\n"""\nimport glob, hashlib, json, os, shutil, sys, threading, time\nfrom pathlib import Path\n\nT0 = time.time()\nMODE = sys.argv[1]\nassert MODE in (\'synth\', \'synthA\', \'control\'), MODE   # synthA: only the parts under an /A/ folder (CE 20/40/60 run)\n\n\ndef log(*a):\n    print(f\'[{MODE} {time.time() - T0:6.0f}s]\', *a, flush=True)\n\n\ndef heartbeat():\n    while True:\n        time.sleep(300)\n        log(\'HEARTBEAT\')\n\n\nthreading.Thread(target=heartbeat, daemon=True).start()\nimport torch  # noqa: E402\nfrom rdkit import rdBase  # noqa: E402\nlog(\'ENV python\', sys.version.split()[0], \'| torch\', torch.__version__, \'| cuda\',\n    torch.cuda.get_device_name(0) if torch.cuda.is_available() else \'NONE\', \'| rdkit\', rdBase.rdkitVersion)\nassert torch.cuda.is_available(), \'no GPU\'\nassert rdBase.rdkitVersion == \'2026.03.3\', rdBase.rdkitVersion\n\nhits = sorted(Path(\'/kaggle/input\').rglob(\'casmi_spectrum_model_v1/train.py\'))\nassert len(hits) == 1, hits\nkit = hits[0].parent\nstage = Path(f\'/kaggle/working/kit_{MODE}\')\nshutil.copytree(kit, stage, dirs_exist_ok=True)\nsrc = (stage / \'prepare.py\').read_text()\nOLD = "\'smiles\':[\'smiles\',\'canonical_smiles\']"\nif OLD in src:\n    (stage / \'prepare.py\').write_text(src.replace(OLD, "\'smiles\':[\'smiles\',\'canonical_smiles\',\'normalized_smiles\']"))\nsys.path.insert(0, str(stage))\nimport prepare, train  # noqa: E402\n\n# Precomputed features.structure() results (analysis/synth/struct_cache.py, same RDKit): prepare.py otherwise runs the\n# tautomer canonicaliser once per synthetic SMILES on one core (7+ h for ~1M GLACIER spectra).\n_sc = sorted(glob.glob(\'/kaggle/input/**/struct_cache.parquet\', recursive=True))\nif _sc:\n    import numpy as _np, pandas as _pd\n    _t = _pd.read_parquet(_sc[0])\n    _t = _t[_t.key.notna()]\n    _SC = dict(zip(_t.smiles, zip(_t.key, _t.canonical, _t.formula, _t.mass, _t.fp_packed)))\n    del _t\n    _orig_structure = prepare.structure\n\n    def _structure(s, nbits=2048):\n        v = _SC.get(s) if nbits == 2048 else None\n        if v is None:\n            return _orig_structure(s, nbits)\n        return v[0], v[1], v[2], v[3], _np.unpackbits(_np.frombuffer(v[4], _np.uint8))[:nbits]\n    prepare.structure = _structure\n    log(\'STRUCT_CACHE\', _sc[0], len(_SC), \'smiles\')\n\ncfg = json.loads((kit / \'config.json\').read_text())\ncomp = [p for p in Path(\'/kaggle/input\').rglob(\'train.parquet\') if \'synth\' not in str(p)]\nassert len(comp) == 1, comp\nparts = sorted(glob.glob(\'/kaggle/input/**/synth/part_*.parquet\', recursive=True)\n               + glob.glob(\'/kaggle/input/**/synth[AB]_part_*.parquet\', recursive=True)   # flat casmi26-synth-parts\n               + glob.glob(\'/kaggle/working/synth/part_*.parquet\'))      # same-session spectra (casmi26-synth-full)\nif MODE == \'synthA\':\n    parts = [p for p in parts if \'/A/\' in p or os.path.basename(p).startswith(\'synthA_\')]\nif MODE != \'control\':\n    n = int(os.environ.get(\'SYNTH_PARTS\', \'0\'))\n    parts = parts[:n] if n else parts\n    assert parts, \'no synth/part_*.parquet attached (casmi26-synth-sim output)\'\ncfg.update(train_path=str(comp[0]), work=f\'/kaggle/working/cache_{MODE}\', output=f\'/kaggle/working/out_s{MODE}\',\n           epochs=80, holdout_hours=float(os.environ.get(\'HOLDOUT_HOURS\', \'4.0\')),   # bgunshui 5 h + 6 h; cut to fit 12 h\n           refit_hours=float(os.environ.get(\'REFIT_HOURS\', \'4.5\')), refit_full=os.environ.get(\'REFIT\', \'1\') == \'1\',\n           external_paths=parts if MODE != \'control\' else [], seed=20261023)\nlog(\'CFG\', json.dumps({k: cfg[k] for k in (\'seed\', \'epochs\', \'batch_size\', \'steps_per_epoch\', \'holdout_hours\', \'refit_hours\')}),\n    \'| synth parts\', len(cfg[\'external_paths\']))\n\naudit = prepare.prepare(cfg)\nlog(\'PREP_AUDIT\', json.dumps(audit)[:1200])\nwork, out = Path(cfg[\'work\']), Path(cfg[\'output\'])\nout.mkdir(parents=True, exist_ok=True)\nshutil.copy2(work / \'data_audit.json\', out / \'data_audit.json\')\nimport pandas as pd  # noqa: E402\nours = pd.read_parquet(work / \'molecules.parquet\', columns=[\'key\', \'split\'])\nref = pd.read_parquet(kit / \'molecules.parquet\', columns=[\'key\', \'split\'])\na, b = set(ours.key[ours.split == \'validation\']), set(ref.key[ref.split == \'validation\'])\nlog(\'HOLDOUT match with sanpier molecules.parquet\', len(a & b), \'of\', len(b), \'| ours\', len(a))\nassert len(a & b) >= 0.99 * len(b), \'holdout differs from the bench holdout: the bench would leak\'\nlog(\'PREP_DONE\')\n\nresult = train.run(cfg)\nlog(\'TRAIN_RESULT\', json.dumps(result))\n(out / \'training_result.json\').write_text(json.dumps(result, indent=2))\nshutil.copy2(kit / \'config.json\', out / \'config_used.json\')\nfor name in (\'model.py\', \'features.py\'):\n    shutil.copy2(kit / name, out / name)\nfor p in sorted(out.iterdir()):\n    log(\'ARTIFACT\', p.name, p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest()[:16])\nshutil.rmtree(work, ignore_errors=True)\nshutil.rmtree(stage, ignore_errors=True)\nlog(f\'SYNTH_TRAIN_{MODE.upper()}_DONE\')\n')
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
