# ===== FRIGID + our fine-tuned MIST on the second T4 (background; the pipeline below runs unchanged on GPU 0) =====
# Mechanics from heliosli casmi26-0-489 cell 11. A watcher process installs FRIGID's wheels into its own site, waits for
# the pipeline's control export (submission_control_V2.csv + neural_candidate_features.parquet for library_max), then runs
# frigid_runner.py with CUDA_VISIBLE_DEVICES=1 until FRIGID_DEADLINE (one JSON line per molecule in frigid_ft.jsonl).
# The merge cell at the end reads whatever is finished. Any failure here leaves the submission untouched.
# Commit run (not the scoring rerun): smoke test on 2 visible molecules from the dataset's smoke_submission.csv.
import subprocess, tarfile, zipfile, textwrap
FRIGID_HOURS = 8.0 if IS_RERUN else 0.5          # runner stops starting molecules after this (notebook clock)
FRIGID_DEADLINE = NB_T0 + FRIGID_HOURS * 3600
FRIGID_OUT, FRIGID_LOG = ROOT / 'frigid_ft.jsonl', ROOT / 'frigid_ft.log'
FRIGID_PROC = None
# distributions always taken from our wheels (FRIGID was validated with these versions); other wheels only fill gaps
FRIGID_FORCE = {'transformers', 'tokenizers', 'huggingface_hub', 'safetensors', 'omegaconf', 'antlr4_python3_runtime',
                'hydra_core', 'lightning', 'lightning_utilities', 'torchmetrics', 'bionemo_moco', 'jaxtyping',
                'wadler_lindig', 'safe_mol', 'datamol', 'selfies', 'loguru', 'datasets', 'fsspec', 'dill',
                'multiprocess', 'xxhash', 'pyarrow_hotfix', 'accelerate', 'pot'}
try:
    _src = next(p.parent for p in INPUT.rglob('frigid_runner.py') if (p.parent / 'DLM_plain.pt').exists())
    _fa = ROOT / 'frigid_assets'; _fa.mkdir(exist_ok=True)
    for _f in _src.iterdir():   # folders may arrive as folders, <name>.tar or <name>.zip depending on the upload mode
        _stem = _f.name.rsplit('.', 1)[0] if _f.suffix in ('.tar', '.zip') else _f.name
        _dst = _fa / _stem
        if _dst.exists():
            continue
        if _f.suffix in ('.tar', '.zip') and _stem in ('src', 'hf', 'patches', 'wheels'):
            (tarfile.open(_f) if _f.suffix == '.tar' else zipfile.ZipFile(_f)).extractall(_dst)
            if (_dst / _stem).is_dir() and len(list(_dst.iterdir())) == 1:   # archive kept its top folder
                (_dst / _stem).rename(_fa / (_stem + '_x')); _dst.rmdir(); (_fa / (_stem + '_x')).rename(_dst)
        else:
            _dst.symlink_to(_f)
    print('[frigid] assets', _src, '->', sorted(p.name for p in _fa.iterdir()))
    assert (_fa / 'src/dlm').is_dir() and list((_fa / 'wheels').glob('*.whl')), 'incomplete FRIGID assets'
    _sub = ROOT / 'submission_control_V2.csv' if IS_RERUN else _fa / 'smoke_submission.csv'
    (ROOT / 'frigid_watch.py').write_text(textwrap.dedent(f"""
        import importlib.metadata as md, json, re, shutil, subprocess, sys, time
        from pathlib import Path
        root, fa, site, deadline = Path({str(ROOT)!r}), Path({str(_fa)!r}), Path({str(ROOT / 'frigid_site')!r}), {FRIGID_DEADLINE!r}
        force = {sorted(FRIGID_FORCE)!r}
        def log(**k): print(json.dumps(dict(k, t=round(time.time(), 1))), flush=True)
        whl = []
        for w in sorted(fa.glob('wheels/*.whl')):
            d = re.sub(r'[-_.]+', '_', w.name.split('-')[0]).lower()
            try:
                md.distribution(d); have = True
            except Exception:
                have = False
            if d in force or not have:
                whl.append(str(w))
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '--quiet', '--target', str(site)] + whl, check=True)
        shutil.copy2(fa / 'patches/safe__init__.py', site / 'safe/__init__.py')   # import only safe.converter (as offline)
        shutil.copytree(fa / 'hf', root / 'frigid_hf', dirs_exist_ok=True)       # HF cache must be writable
        log(event='installed', wheels=len(whl))
        while not (root / 'submission_control_V2.csv').exists():   # written right after the pipeline's choose_and_submit
            if time.time() > deadline:
                sys.exit('no pipeline export before the deadline')
            time.sleep(20)
        time.sleep(20)
        log(event='export_seen')
        sys.exit(subprocess.run([sys.executable, str(fa / 'frigid_runner.py'), '--assets', str(fa), '--test', {str(COMP / 'test.parquet')!r},
                                 '--submission', {str(_sub)!r}, '--libmax', str(root / 'neural_candidate_features.parquet'),
                                 '--out', {str(FRIGID_OUT)!r}, '--deadline', str(deadline)]).returncode)
    """))
    _env = dict(os.environ, CUDA_VISIBLE_DEVICES='1', PYTHONPATH=str(ROOT / 'frigid_site'), HF_HUB_OFFLINE='1',
                TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1', HF_HUB_CACHE=str(ROOT / 'frigid_hf'))
    FRIGID_PROC = subprocess.Popen([sys.executable, str(ROOT / 'frigid_watch.py')], env=_env, cwd=str(ROOT),
                                   stdout=open(FRIGID_LOG, 'w'), stderr=subprocess.STDOUT)
    print('[frigid] watcher pid', FRIGID_PROC.pid, '| deadline %.2f h' % FRIGID_HOURS, '| submission', _sub)
except Exception as exc:
    FRIGID_PROC = None
    print('[frigid] not started:', repr(exc)[:300])
