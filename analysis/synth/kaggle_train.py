"""One training run of the public scorer recipe (bgunshui/casmi26-scorer-train-public: sanpier kit, 80 epochs; budgets
4 h + 4.5 h here so the run fits a 12 h session) on Kaggle, with or without the GLACIER synthetic spectra of casmi26-synth-sim. Run by casmi26-synth-train, one
process per GPU:  python kaggle_train.py synth|control
The kit seed 20261023 is kept, so the 10% holdout is sanpier's molecules.parquet 'validation' split (= our bench_np
holdout; asserted below) and prepare.py drops every synthetic spectrum of a holdout molecule from training.
"""
import glob, hashlib, json, os, shutil, sys, threading, time
from pathlib import Path

T0 = time.time()
MODE = sys.argv[1]
assert MODE in ('synth', 'synthA', 'control'), MODE   # synthA: only the parts under an /A/ folder (CE 20/40/60 run)


def log(*a):
    print(f'[{MODE} {time.time() - T0:6.0f}s]', *a, flush=True)


def heartbeat():
    while True:
        time.sleep(300)
        log('HEARTBEAT')


threading.Thread(target=heartbeat, daemon=True).start()
import torch  # noqa: E402
from rdkit import rdBase  # noqa: E402
log('ENV python', sys.version.split()[0], '| torch', torch.__version__, '| cuda',
    torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE', '| rdkit', rdBase.rdkitVersion)
assert torch.cuda.is_available(), 'no GPU'
assert rdBase.rdkitVersion == '2026.03.3', rdBase.rdkitVersion

hits = sorted(Path('/kaggle/input').rglob('casmi_spectrum_model_v1/train.py'))
assert len(hits) == 1, hits
kit = hits[0].parent
stage = Path(f'/kaggle/working/kit_{MODE}')
shutil.copytree(kit, stage, dirs_exist_ok=True)
src = (stage / 'prepare.py').read_text()
OLD = "'smiles':['smiles','canonical_smiles']"
if OLD in src:
    (stage / 'prepare.py').write_text(src.replace(OLD, "'smiles':['smiles','canonical_smiles','normalized_smiles']"))
sys.path.insert(0, str(stage))
import prepare, train  # noqa: E402

# Precomputed features.structure() results (analysis/synth/struct_cache.py, same RDKit): prepare.py otherwise runs the
# tautomer canonicaliser once per synthetic SMILES on one core (7+ h for ~1M GLACIER spectra).
_sc = sorted(glob.glob('/kaggle/input/**/struct_cache.parquet', recursive=True))
if _sc:
    import numpy as _np, pandas as _pd
    _t = _pd.read_parquet(_sc[0])
    _t = _t[_t.key.notna()]
    _SC = dict(zip(_t.smiles, zip(_t.key, _t.canonical, _t.formula, _t.mass, _t.fp_packed)))
    del _t
    _orig_structure = prepare.structure

    def _structure(s, nbits=2048):
        v = _SC.get(s) if nbits == 2048 else None
        if v is None:
            return _orig_structure(s, nbits)
        return v[0], v[1], v[2], v[3], _np.unpackbits(_np.frombuffer(v[4], _np.uint8))[:nbits]
    prepare.structure = _structure
    log('STRUCT_CACHE', _sc[0], len(_SC), 'smiles')

cfg = json.loads((kit / 'config.json').read_text())
comp = [p for p in Path('/kaggle/input').rglob('train.parquet') if 'synth' not in str(p)]
assert len(comp) == 1, comp
parts = sorted(glob.glob('/kaggle/input/**/synth/part_*.parquet', recursive=True)
               + glob.glob('/kaggle/input/**/synth[AB]_part_*.parquet', recursive=True)   # flat casmi26-synth-parts
               + glob.glob('/kaggle/working/synth/part_*.parquet'))      # same-session spectra (casmi26-synth-full)
if MODE == 'synthA':
    parts = [p for p in parts if '/A/' in p or os.path.basename(p).startswith('synthA_')]
if MODE != 'control':
    n = int(os.environ.get('SYNTH_PARTS', '0'))
    parts = parts[:n] if n else parts
    assert parts, 'no synth/part_*.parquet attached (casmi26-synth-sim output)'
cfg.update(train_path=str(comp[0]), work=f'/kaggle/working/cache_{MODE}', output=f'/kaggle/working/out_s{MODE}',
           epochs=80, holdout_hours=float(os.environ.get('HOLDOUT_HOURS', '4.0')),   # bgunshui 5 h + 6 h; cut to fit 12 h
           refit_hours=float(os.environ.get('REFIT_HOURS', '4.5')), refit_full=os.environ.get('REFIT', '1') == '1',
           external_paths=parts if MODE != 'control' else [], seed=20261023)
log('CFG', json.dumps({k: cfg[k] for k in ('seed', 'epochs', 'batch_size', 'steps_per_epoch', 'holdout_hours', 'refit_hours')}),
    '| synth parts', len(cfg['external_paths']))

audit = prepare.prepare(cfg)
log('PREP_AUDIT', json.dumps(audit)[:1200])
work, out = Path(cfg['work']), Path(cfg['output'])
out.mkdir(parents=True, exist_ok=True)
shutil.copy2(work / 'data_audit.json', out / 'data_audit.json')
import pandas as pd  # noqa: E402
ours = pd.read_parquet(work / 'molecules.parquet', columns=['key', 'split'])
ref = pd.read_parquet(kit / 'molecules.parquet', columns=['key', 'split'])
a, b = set(ours.key[ours.split == 'validation']), set(ref.key[ref.split == 'validation'])
log('HOLDOUT match with sanpier molecules.parquet', len(a & b), 'of', len(b), '| ours', len(a))
assert len(a & b) >= 0.99 * len(b), 'holdout differs from the bench holdout: the bench would leak'
log('PREP_DONE')

result = train.run(cfg)
log('TRAIN_RESULT', json.dumps(result))
(out / 'training_result.json').write_text(json.dumps(result, indent=2))
shutil.copy2(kit / 'config.json', out / 'config_used.json')
for name in ('model.py', 'features.py'):
    shutil.copy2(kit / name, out / name)
for p in sorted(out.iterdir()):
    log('ARTIFACT', p.name, p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest()[:16])
shutil.rmtree(work, ignore_errors=True)
shutil.rmtree(stage, ignore_errors=True)
log(f'SYNTH_TRAIN_{MODE.upper()}_DONE')
