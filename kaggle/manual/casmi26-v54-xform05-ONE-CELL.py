# ===== CASMI26 one-cell notebook: v54-xform05 (account ditygr) =====
# Settings this cell needs (it stops in the first minute if one is wrong):
#   Accelerator GPU T4 x2 | Internet OFF | Python 3.12 environment | these datasets attached:
#     prvsiyan/casmi26-fp-models-v2
#     dmitriigluzdov/casmi26-pubchem-popularity-prior
#     prvsiyan/casmi26-ranker-features
#     megayak/casmi26-simulated-ranker-rows
#     ahmedberatozer/casmi26-fpnet-full1
#     ahmedberatozer/casmi26-glacier
#     ahmedberatozer/casmi26-iceberg
#     ahmedberatozer/casmi26-pubchem-tier
#     ahmedberatozer/casmi26-v2-pool
#     ahmedberatozer/casmi26-v3-models
#     ahmedberatozer/casmi26-v4b-models
#     prvsiyan/chebi-lipidmaps-casmi26
#     prvsiyan/coconut-casmi26-candidates
#     metric/rdkit-2026-3-3-wheel
import sys, glob, subprocess
_need = ['prvsiyan/casmi26-fp-models-v2', 'dmitriigluzdov/casmi26-pubchem-popularity-prior', 'prvsiyan/casmi26-ranker-features', 'megayak/casmi26-simulated-ranker-rows', 'ahmedberatozer/casmi26-fpnet-full1', 'ahmedberatozer/casmi26-glacier', 'ahmedberatozer/casmi26-iceberg', 'ahmedberatozer/casmi26-pubchem-tier', 'ahmedberatozer/casmi26-v2-pool', 'ahmedberatozer/casmi26-v3-models', 'ahmedberatozer/casmi26-v4b-models', 'prvsiyan/chebi-lipidmaps-casmi26', 'prvsiyan/coconut-casmi26-candidates', 'metric/rdkit-2026-3-3-wheel']
_missing = [d for d in _need if not glob.glob('/kaggle/input/**/' + d.split('/')[1], recursive=True)]
_gpus = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout.count('GPU ')
_problems = []
if sys.version_info[:2] != (3, 12):
    _problems.append(f'Python is {sys.version_info[0]}.{sys.version_info[1]}, need 3.12 (use Copy & Edit of a ditygr casmi26 notebook)')
if _gpus < 1:
    _problems.append('no GPU: set Accelerator to GPU T4 x2')
if _missing:
    _problems.append('datasets not attached: ' + ', '.join(_missing))
if _problems:
    raise SystemExit('SETUP PROBLEM -> fix and run again:\n  - ' + '\n  - '.join(_problems))
print('setup check OK: python', sys.version.split()[0], '| GPUs', _gpus, '| datasets', len(_need))

# ===== part 1 of 22 =====
# CASMI26 v4n = v4i + ICE_LAM = GL_LAM = 1.0 (v4l, LB 0.380) + engine FP bank fpnet_full1 (v4m, LB 0.378)
# CASMI26 v4i = v4h + PubChem-only channel pass-1 depth N1 1000 -> 5000 (recall; gate/slots unchanged)
# CASMI26 v4h = v4g + GLACIER third re-scoring term: z(ranker) + 0.5 z(ICEBERG) + 0.5 z(GLACIER) (casmi26-glacier)
# casmi26 v28 = v17 + pool popularity re-rank of the base list (mu 0.15, mode A); v17 = Ahmed v4g + popularity prior in the PubChem list (see make_v17.py)
# CASMI26 v4f = v4b (FPNet A engine bank, LB 0.354) + ICEBERG post-ranker isomer re-scoring = the v3.6 model (v1 engine + FPNet A + moderate generation + gated PubChem channel, LB 0.358)
# + fe_v4 feature families computed on the SAME v1 engine run (derivation evidence / class-3 priors, fragmentation 2.0,
# analog-structure relations, DreamsFP views) + a ranker retrained on the v1-engine simulation sim1x with them.
# Built by work/analysis/fe_v4/build_v4v1.py -- edit there.
import os, sys, glob, re, subprocess, time, json, hashlib, pickle
T0 = time.time()
LIB_TAU, REL_TH = 0.9, 600.0
TOPN, ICE_LAM, ICE_BUDGET, ICE_PC = 60, 1.0, 5400, True
SLOTS_AGG, SLOTS_GENTLE = [2, 4, 6, 8, 10], [4, 8, 12, 16, 20]
os.makedirs('/kaggle/working/numba_cache', exist_ok=True)
os.environ['NUMBA_CACHE_DIR'] = '/kaggle/working/numba_cache'
def find(pattern):
    hits = sorted(glob.glob(f'/kaggle/input/**/{pattern}', recursive=True), key=len)
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]
def sha256(path, n=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(n), b''):
            h.update(b)
    return h.hexdigest()
POP_LAM, POP_UNION = 0.25, 200            # v17: popularity prior for the PubChem-only list
os.environ['CASMI_POP_DIR'] = os.path.dirname(find('pc_lsid.npy')); os.environ['CASMI_POP_LAM'] = str(POP_LAM); os.environ['CASMI_POP_UNION'] = str(POP_UNION)
print('v17 popularity prior', POP_LAM, POP_UNION, os.environ['CASMI_POP_DIR'])
tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
whl = [w for w in glob.glob('/kaggle/input/**/rdkit-*.whl', recursive=True) if tag in w]
print('rdkit wheel:', whl)
r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', whl[0]], capture_output=True, text=True)
print(r.stdout[-500:], r.stderr[-500:])
import rdkit; print('rdkit', rdkit.__version__)
V4CODE = os.path.dirname(os.path.dirname(find('casmi26-v4b-models/**/casmi/engine.py')))
V4MOD = os.path.dirname(find('casmi26-v4b-models/**/MANIFEST.json'))
V3CODE = os.path.dirname(os.path.dirname(find('casmi26-v3-models/**/casmi/engine.py')))
V3MOD = os.path.dirname(find('casmi26-v3-models/**/ranker_0.pkl'))
POOL_DIR = os.path.dirname(find('pool_meta.parquet'))
PC_DIR = os.path.dirname(find('pc_smiles.npy'))
COMP = os.path.dirname(find('test.parquet'))
MAN = json.load(open(os.path.join(V4MOD, 'MANIFEST.json')))
bad = []
for rel, h in sorted(MAN['files'].items()):
    p = os.path.join(V4CODE, rel[len('code/'):]) if rel.startswith('code/') else os.path.join(V4MOD, rel)
    if not os.path.exists(p) or sha256(p) != h:
        bad.append(rel)
assert not bad, f'dataset files differ from MANIFEST.json: {bad}'
print('V4CODE', V4CODE, '\nV4MOD', V4MOD, '\nV3CODE', V3CODE, '\nPOOL', POOL_DIR, '\nPC', PC_DIR, '\nCOMP', COMP)
print(f"{len(MAN['files'])} files match MANIFEST.json; families {MAN['families']}", f'{time.time()-T0:.0f}s')

# ===== part 2 of 22 =====
# ===== v54-xform05 (base v54) knobs: {'ICE_GATE_TAU': -1.0, 'ENG_PAIR_W': 0.15, 'FINAL_CLEAN': 1, 'PROMO_S_TAU': 6.0, 'PROMO_POP_TAU': 5.0, 'PROMO_REL_TAU': 250.0, 'METRIC_FUSE': 1, 'METRIC_TAIL': 1, 'ICE_NOGL': 1, 'FRAG_GAP_LAM': 1.0, 'GL_ALLCAND': 1, 'GL_XFORM_LAM': 0.5}
# =====: experiments edit only this dict =====
CFG = dict(
    POOLPOP_MU=0.15,                  # popularity weight in the engine-1 list re-rank (pop units: log1p SID + log1p PMID)
    POP_LAM=0.25, POP_UNION=200,      # PubChem-only channel popularity weight and popularity union depth
    NP_W_LOTUS=0.0, NP_W_NPATLAS=0.0, # extra prior (pop units) for LOTUS / NPAtlas members in the engine-1 re-rank
    TOPN=60, ICE_LAM=1.0, GL_LAM=1.0, ICE_BUDGET=5400, GL_BUDGET=4000,
    ALPHA=0.6, KRR=3.0,               # weighted reciprocal-rank fusion: engine-2 weight and rank offset
    LIB_TAU=0.9, REL_TH=600.0,        # PubChem merge gate
    FINAL_FILTER='none',              # probe: 'none' | 'train' | 'coconut' | 'pubchem' | 'gen'
    POOLCH_BETA=0.0, POOLCH_POP_LAM=0.25,   # v32 clean pool channel: RRF vote weight on the final list, its popularity weight
    FINAL_SOURCE='v29',               # 'v29' or 'poolch' (probe: submit the clean pool channel alone)
    TRAIN_GATE_TAU=0.0,               # v33: train candidates with library max-sim below this move behind the others
    VEND_W_NPSPEC=0.0, VEND_W_BIOACT=0.0, VEND_W_TCM=0.0, VEND_W_LNVEND=0.0,   # v34 vendor bonus (pop units)
    FINAL_POP_LAM=0.0,                # v31: popularity as a third re-scorer of same-formula groups in the final list
    ENG_PAIR_W=0.15,                   # v45: engine-2 pair-LambdaRank tail weight (public v44: 0.15, top-1 kept; 0 = off)
    ICE_MAX_MOLS=0,                   # v45: ICEBERG only for the N molecules with the lowest lib_max (0 = all)
    ICE_GATE_TAU=-1.0,                # v45: ICEBERG only for molecules with lib_max below this
    FINAL_CLEAN=1,                    # v45: 1 = drop unparsable SMILES and score-key duplicates from the final lists
    ICE_MH_ONLY=0,                    # v45: 1 = ICEBERG uses [M+H]+ spectra only (GLACIER already does)
    ENG1_BANK='full1',                # v45: engine-1 FPNet bank: 'full1' | 'full1+A' | 'full1+A+B' (logits averaged)
    PC_BANK='AB',                     # v45: PubChem-channel FPNet bank: 'AB' (v3 A+B) | 'AB+full1'
    FUSE_MODE='z',                    # v45: isomer re-scoring: 'z' (public, per-group z) | 'global' (one scale per column)
    GL_BASE=0,                        # v46: 1 = GLACIER also re-scores the engine-1 base lists when ICEBERG has no scores
    PROMO_S_TAU=6.0, PROMO_POP_TAU=5.0,   # v47: top PubChem-only guess -> rank 1 if S > S_TAU and pop >= POP_TAU (public b417: 6, 5)
    PROMO_REL_TAU=250.0,               # v47: ... or if rel (PubChem f.z lead over the best pool f.z) > this (public V18: 250)
    ENG_SEEDS=2, ENG_N_ANALOG=200,    # v48: engine-2 ranker seeds and analog depth (public Apex v180: 4, 250)
    ADDUCT_RECON=0,                   # v48: 1 = snap mislabelled adducts to the molecule's median neutral mass (v180)
    SHIELD_LIB=0, SHIELD_CONS=0,      # v48: keep rank 1 fixed for a library hit (lib_max >= LIB_TAU) / when both engines agree
    ALPHA_LOW=0.0, ALPHA_LOW_TAU=0.70,  # v48: engine-2 RRF weight when lib_max < ALPHA_LOW_TAU (0 = off; v180: 0.70)
    DIVERSIFY=0, BACKFILL=0,          # v48: formula cap in ranks 8-25 / fill lists shorter than 25 from engine 2 (v180)
    PC_JOIN_N=0, PC_JOIN_MAX_LIB=0.7,  # v49: best N PubChem-only proposals enter the v1 engine when library_max < MAX_LIB
    PC_JOIN_ORDER='first',            #   (public huseyinemreaksoy join, LB 0.409 -> 0.420 with N 50, max lib 0.7); 0 = off
    METRIC_FUSE=1,                    # v50: two-engine RRF with one vote per OFFICIAL metric identity per engine, ranks
                                      #   compacted after duplicates (public flexonafft "metric-identity fusion", LB 0.436)
    METRIC_TAIL=1,                    # v50: final pass: drop metric-identity duplicates, fill free slots from the fusion
                                      #   overflow, base tail, engine 2 and PubChem lists; never demotes (public V1.1)
    FUSE_N=40,                        # v51: fused-list depth GLACIER re-orders (public samanyu1808 casmi-v13: 80)
    ICE_NOGL=1,                       # v51: 1 = ICEBERG runs only for molecules without [M+H]+ spectra (GLACIER blind) and
                                      #   re-orders only their final fused list and PubChem list (public casmi-v14, LB 0.438)
    FRAG_GAP_LAM=1.0,                 # v52: MetFrag-lite weight for final lists no simulator covers (public 'gap': 0.5)
    GL_NOMH=0,                        # v52: 1 = GLACIER scores [M+Na]+ spectra of molecules without any [M+H]+ spectrum
    CONS_BACKFILL=0,                  # v53: weak-library molecules (lib_max < LIB_TAU): base-list ranks 26-TOPN that engine 2
                                      #   also lists get their engine-1 vote 1/(KRR + rank) back (public consensus backfill)
    GL_ALLCAND=1,                     # v54: 1 = GLACIER/ICEBERG score every listed candidate, not only same-formula groups
                                      #   of >= 2 inside each source list (singletons stay unscored today)
    GL_XFORM_LAM=0.5,                 # v54: > 0 = after the same-formula re-rank, re-order the whole fused list by
                                      #   z(1/(KRR+rank)) + lam z(GLACIER) across formulas (needs GL_ALLCAND for coverage)
    FRAG_ALL_LAM=0.0,                 # v54: > 0 = MetFrag-lite as a 2nd re-scorer next to GLACIER in every same-formula group
)
os.environ['CASMI_ENG_PAIR_W'] = str(CFG['ENG_PAIR_W'])
POP_LAM, POP_UNION = CFG['POP_LAM'], CFG['POP_UNION']
os.environ['CASMI_POP_LAM'] = str(POP_LAM); os.environ['CASMI_POP_UNION'] = str(POP_UNION)
LIB_TAU, REL_TH = CFG['LIB_TAU'], CFG['REL_TH']
TOPN, ICE_LAM, ICE_BUDGET = CFG['TOPN'], CFG['ICE_LAM'], CFG['ICE_BUDGET']
VEND_W = [CFG['VEND_W_NPSPEC'], CFG['VEND_W_BIOACT'], CFG['VEND_W_TCM'], CFG['VEND_W_LNVEND']]
VEND_DIR = os.path.dirname(find('pc_vflags.npy')) if any(VEND_W) else ''
os.environ['CASMI_VEND_DIR'] = VEND_DIR; os.environ['CASMI_VEND_W'] = ','.join(str(w) for w in VEND_W)
def vend_bonus(vf, nv):
    vf = np.asarray(vf).astype(np.int64); nv = np.asarray(nv).astype(np.float64)
    return (VEND_W[0] * ((vf & 1) > 0) + VEND_W[1] * ((vf & 2) > 0) + VEND_W[2] * ((vf & 16) > 0)
            + VEND_W[3] * np.log1p(nv))
print('v30 CFG', CFG)


# ===== part 3 of 22 =====
# SMOKE switch: commits (dummy test) run 12 molecules; the scoring rerun (hidden test) runs everything.
import pandas as pd, hashlib
_te = pd.read_parquet(os.path.join(COMP, 'test.parquet'), columns=['molecule_id', 'spectrum_id'])
_sig = hashlib.md5(','.join(sorted(_te.spectrum_id.astype(str))).encode()).hexdigest()
IS_RERUN = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or _sig != '654e030e4173780e945252b4a5adf70b'
SMOKE_N = 12
if not IS_RERUN:
    SM = '/kaggle/working/smoke_comp'; os.makedirs(SM, exist_ok=True)
    _full = pd.read_parquet(os.path.join(COMP, 'test.parquet'))
    _keep = sorted(_full.molecule_id.unique())[:SMOKE_N]
    _full[_full.molecule_id.isin(_keep)].to_parquet(os.path.join(SM, 'test.parquet'))
    for _f in ['train.parquet', 'sample_submission.csv']:
        if not os.path.exists(os.path.join(SM, _f)):
            os.symlink(os.path.join(COMP, _f), os.path.join(SM, _f))
    COMP = SM
    ICE_BUDGET = 300
print('RERUN', IS_RERUN, '| sig', _sig, '| COMP', COMP, '| ICE_BUDGET', ICE_BUDGET)


# ===== part 4 of 22 =====
# v45: optional engine-2 pair-LambdaRank tail (public "V44 PairTail Locked Top1", LB 0.417 with partial ICEBERG).
# CFG['ENG_PAIR_W'] = 0 keeps the v29 engine exactly (the pair model is not even trained).
FIT_LAMBDA = '''def fit_lambda_rankers(rank_train_path, priors=(0.35, 0.55)):
    """v45 (public v44): groupwise LambdaRank on megayak's fp-pair simulation rows."""
    from lightgbm import LGBMRanker
    z = np.load(rank_train_path, allow_pickle=True)
    X, Y, S, G = z["X"], z["Y"], z["S"], z["G"]
    _, group = np.unique(G, return_counts=True)
    models = []
    for i, prior in enumerate(priors):
        model = LGBMRanker(objective="lambdarank", metric="map", eval_at=(1, 5, 25), lambdarank_truncation_level=25,
                           n_estimators=350, learning_rate=0.035, num_leaves=31, min_child_samples=80,
                           colsample_bytree=0.85, reg_lambda=1.0, random_state=20261003 + i, n_jobs=-1, verbosity=-1)
        model.fit(X, Y, group=group.astype(np.int32), sample_weight=np.where(S == 0, prior, 1.0 - prior))
        models.append(model)
    log(f"pair LambdaRank: {len(models)} models on {X.shape[0]:,} rows x {X.shape[1]} features")
    return models, [str(b) for b in z["blocks"]]


'''


def ENG_PATCH(files):
    src = files['casmi_engine.py']

    def rep(a, b):
        nonlocal src
        assert src.count(a) == 1, ('engine patch anchor not found exactly once', a[:70])
        src = src.replace(a, b)

    rep('        out[r["mid"]] = np.mean([m.predict_proba(Xm)[:, 1] for m in rankers], axis=0)',
        '        out[r["mid"]] = np.mean([m.predict_proba(Xm)[:, 1] if hasattr(m, "predict_proba") else m.predict(Xm)'
        ' for m in rankers], axis=0)')
    rep('def score_molecules(recs, rankers, blocks, use_fp):', FIT_LAMBDA + 'def score_molecules(recs, rankers, blocks, use_fp):')
    rep('fp_model_paths, workers=4, limit=0, w_pv=0.88):', 'fp_model_paths, pair_rank_path=None, workers=4, limit=0, w_pv=0.88):')
    rep('    del ours\n    pvr, nfeat',
        '    del ours\n    s_pair = None\n    if pair_rank_path:\n        pair_models, pair_blocks = fit_lambda_rankers(pair_rank_path)\n'
        '        s_pair = score_molecules(recs, pair_models, pair_blocks, use_fp=True)\n        del pair_models\n    pvr, nfeat')
    rep('    return subs, recs, {"pv": s_pv, "ours": s_ours}', '    return subs, recs, {"pv": s_pv, "ours": s_ours, "pair_lambda": s_pair}')
    out = dict(files)
    out['casmi_engine.py'] = src
    return out


ENG_RUNNER_V45 = '''"""Our engine (two-ranker, BIO + AFIX) -> {molecule_id: {smiles: [...], keys: [...]}} (blend order, top 40).
v45: CASMI_ENG_PAIR_W > 0 adds the pair-LambdaRank tail of public v44 (rank blend, the blend top-1 stays first)."""
import os, sys, json, time
import numpy as np
if __name__ == '__main__':
    here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
    test, train, sample, out = sys.argv[1:5]
    PAIR_W = float(os.environ.get('CASMI_ENG_PAIR_W', '0') or 0)
    import casmi_engine as E
    _orig_find = E.find
    def _find(n):                                  # v4g ships its own fp_bits.npy (10,226 bits): take prvsiyan's 6,930
        if n == 'fp_bits.npy':
            return os.path.join(os.path.dirname(_orig_find('coco_fp.npy')), 'fp_bits.npy')
        return _orig_find(n)
    E.find = _find
    E.RANK.W_A = (0.35, 0.55); E.RANK.SEEDS = (0, 1); E.CFG.N_ANALOG = 200
    import glob
    fp_models = sorted(p for p in glob.glob('/kaggle/input/**/fp_*.pt', recursive=True) if 'casmi26-fp-models-v2' in p)
    print('engine fp models', fp_models, '| pair tail weight', PAIR_W, flush=True)
    T0 = time.time()
    subs, recs, S = E.main(test, train, sample, E.find('sim_rank_rows_nofp.npz'), E.find('rank_train.npz'), fp_models,
                           pair_rank_path=E.find('sim_rank_rows_fppair.npz') if PAIR_W > 0 else None,
                           workers=os.cpu_count(), w_pv=0.88)
    bl = E.blend_scores(S['pv'], S['ours'], 0.88)
    pair = S.get('pair_lambda')
    def rank01(x):
        x = np.asarray(x, dtype=float)
        o = np.argsort(-x, kind='mergesort')
        r = np.empty(len(x), dtype=float); r[o] = np.arange(len(x))
        return 1.0 - r / max(1, len(x) - 1)
    stats = {'pair_tail': 0, 'blend_only': 0}
    res = {}
    for r in recs:
        mid = r['mid']
        if mid not in bl:
            continue
        score = np.asarray(bl[mid], dtype=float)
        pm = pair.get(mid) if (PAIR_W > 0 and pair is not None) else None
        if pm is not None and len(pm) == len(score) and np.isfinite(pm).all():
            base = score
            score = (1.0 - PAIR_W) * rank01(base) + PAIR_W * rank01(pm) + 1e-9 * base
            score[int(np.argmax(base))] = float(np.max(score)) + 1.0
            stats['pair_tail'] += 1
        else:
            stats['blend_only'] += 1
        order = np.argsort(-score, kind='mergesort')[:80]
        smis, keys, seen = [], [], set()
        for c in r['cand'][order]:
            s = E.POOL['smiles'][c]; k = E.canon_key(s)
            if k is None or k in seen:
                continue
            seen.add(k); smis.append(s); keys.append(k)
            if len(smis) >= 40:
                break
        res[str(mid)] = dict(smiles=smis, keys=keys)
    json.dump(res, open(out, 'w'))
    print('engine pair stats', stats, flush=True)
    print('engine lists', len(res), f'{time.time()-T0:.0f}s', flush=True)
'''
print('v45 engine patch ready; pair tail weight', CFG['ENG_PAIR_W'])
_seed_old = 'E.RANK.SEEDS = (0, 1); E.CFG.N_ANALOG = 200'   # v48: engine-2 seeds / analog depth (public Apex v180: 4, 250)
assert ENG_RUNNER_V45.count(_seed_old) == 1, 'engine-2 seed anchor missing'
ENG_RUNNER_V45 = ENG_RUNNER_V45.replace(
    _seed_old, f"E.RANK.SEEDS = {tuple(range(int(CFG['ENG_SEEDS'])))}; E.CFG.N_ANALOG = {int(CFG['ENG_N_ANALOG'])}")
print('v48 engine-2 seeds', tuple(range(int(CFG['ENG_SEEDS']))), 'N_ANALOG', int(CFG['ENG_N_ANALOG']))


# ===== part 5 of 22 =====
# Our engine (two-ranker + BIO + AFIX) in a subprocess, then weighted reciprocal-rank fusion with the v4g lists.
ENG_DIR = '/kaggle/working/eng'; os.makedirs(ENG_DIR, exist_ok=True)
ENG_FILES = {'pv.py': '"""prvsiyan analog-propagation pipeline components (public notebook, version of 2026-09-16), copied\nverbatim where possible so local simulations and the Kaggle notebook share one source of truth.\nAdditions are marked `# ADDED`.\n"""\nimport math\nimport numpy as np\nfrom numba import njit, prange\n\n\nclass CFG:\n    PPM_WIN = 10.0\n    PPM_FALLBACK = 30.0\n    INT_FLOOR = 0.002\n    MAX_PEAKS = 256\n    MZ_TOL = 0.01\n    INT_POWER = 1.0\n    ENT_WEIGHT = True\n    ANALOG_WIN = 200.0\n    N_ANALOG = 80\n    SIM_POWER = 3.0\n    W1_PRIORS = (0.30, 0.60)\n    SEEDS = (0, 1, 2, 3)\n    GBM = dict(max_depth=6, max_iter=500, learning_rate=0.03, min_samples_leaf=80, l2_regularization=1.0)\n    TOPN = 25\n\n\n# ----------------------------------------------------------------------------------------------\n# similarity kernels\n# ----------------------------------------------------------------------------------------------\n@njit(cache=True, fastmath=True)\ndef _clean(mz, it, floor, topk, power, ent_weight):\n    n = len(mz)\n    if n == 0: return np.empty(0, np.float32), np.empty(0, np.float32)\n    mx = 0.0\n    for i in range(n):\n        if it[i] > mx: mx = it[i]\n    if mx <= 0: return np.empty(0, np.float32), np.empty(0, np.float32)\n    thr = floor * mx; c = 0\n    for i in range(n):\n        if it[i] >= thr: c += 1\n    idx = np.empty(c, np.int64); j = 0\n    for i in range(n):\n        if it[i] >= thr: idx[j] = i; j += 1\n    if c > topk:\n        v = np.empty(c, np.float32)\n        for i in range(c): v[i] = it[idx[i]]\n        o = np.argsort(v)[c - topk:]\n        k2 = np.empty(topk, np.int64)\n        for i in range(topk): k2[i] = idx[o[i]]\n        k2.sort(); idx = k2; c = topk\n    om = np.empty(c, np.float32); oi = np.empty(c, np.float32)\n    s = 0.0\n    for i in range(c):\n        om[i] = mz[idx[i]]; v = it[idx[i]] ** power; oi[i] = v; s += v\n    if s > 0:\n        for i in range(c): oi[i] /= s\n    if ent_weight:\n        S = 0.0\n        for i in range(c):\n            if oi[i] > 0: S -= oi[i] * np.log(oi[i])\n        if S < 3.0:\n            w = 0.25 + 0.25 * S; s2 = 0.0\n            for i in range(c): oi[i] = oi[i] ** w; s2 += oi[i]\n            if s2 > 0:\n                for i in range(c): oi[i] /= s2\n    return om, oi\n\n\n@njit(cache=True, fastmath=True)\ndef entropy_sim(qmz, qp, cmz, cp, tol):\n    i = 0; j = 0; n = len(qmz); m = len(cmz)\n    SA = 0.0\n    for x in range(n):\n        if qp[x] > 0: SA -= qp[x] * np.log(qp[x])\n    SB = 0.0\n    for x in range(m):\n        if cp[x] > 0: SB -= cp[x] * np.log(cp[x])\n    SAB = 0.0; tot = 0.0\n    buf = np.empty(n + m, np.float64); b = 0\n    while i < n and j < m:\n        d = qmz[i] - cmz[j]\n        if d < -tol: buf[b] = qp[i]; i += 1; b += 1\n        elif d > tol: buf[b] = cp[j]; j += 1; b += 1\n        else: buf[b] = qp[i] + cp[j]; i += 1; j += 1; b += 1\n    while i < n: buf[b] = qp[i]; i += 1; b += 1\n    while j < m: buf[b] = cp[j]; j += 1; b += 1\n    for x in range(b): tot += buf[x]\n    if tot <= 0: return 0.0\n    for x in range(b):\n        v = buf[x] / tot\n        if v > 0: SAB -= v * np.log(v)\n    return 1.0 - (2.0 * SAB - SA - SB) / np.log(4.0)\n\n\n@njit(cache=True, fastmath=True, parallel=True)\ndef search(qmz, qp, cand, off, allmz, allin, tol, floor, topk, power, ent_weight):\n    out = np.zeros(len(cand), np.float32)\n    for k in prange(len(cand)):\n        c = cand[k]; a = off[c]; b = off[c + 1]\n        if b <= a: continue\n        cm, cp = _clean(allmz[a:b], allin[a:b], floor, topk, power, ent_weight)\n        if len(cm) == 0: continue\n        out[k] = entropy_sim(qmz, qp, cm, cp, tol)\n    return out\n\n\n@njit(cache=True, fastmath=True)\ndef entropy_sim_shift(qmz, qp, cmz, cp, tol, shift):\n    a = entropy_sim(qmz, qp, cmz, cp, tol)\n    if shift > -0.001 and shift < 0.001: return a\n    sm = np.empty(len(cmz), np.float32)\n    for i in range(len(cmz)): sm[i] = cmz[i] + shift\n    b = entropy_sim(qmz, qp, sm, cp, tol)\n    return a if a > b else b\n\n\n# ADDED: search over a pre-cleaned store (reps cleaned once instead of on every call)\n@njit(cache=True, fastmath=True, parallel=True)\ndef search_shift_pre(qmz, qp, lo, hi, roff, rmz, rit, tol, shift):\n    out = np.zeros(hi - lo, np.float32)\n    for k in prange(hi - lo):\n        a = roff[lo + k]; b = roff[lo + k + 1]\n        if b <= a: continue\n        out[k] = entropy_sim_shift(qmz, qp, rmz[a:b], rit[a:b], tol, shift[k])\n    return out\n\n\n# ADDED: library search where each reference is shifted by (query precursor - reference precursor):\n# the same molecule measured as a different adduct keeps its neutral losses (modified-cosine idea)\n@njit(cache=True, fastmath=True, parallel=True)\ndef search_shift_rows(qmz, qp, cand, off, allmz, allin, tol, floor, topk, power, ent_weight, shift):\n    out = np.zeros(len(cand), np.float32)\n    for k in prange(len(cand)):\n        c = cand[k]; a = off[c]; b = off[c + 1]\n        if b <= a: continue\n        cm, cp = _clean(allmz[a:b], allin[a:b], floor, topk, power, ent_weight)\n        if len(cm) == 0: continue\n        out[k] = entropy_sim_shift(qmz, qp, cm, cp, tol, shift[k])\n    return out\n\n\n# ADDED: clean a list of spectra into a flat store\n@njit(cache=True)\ndef clean_store(rows, off, allmz, allin, floor, topk, power, ent_weight):\n    n = len(rows)\n    lens = np.zeros(n + 1, np.int64)\n    tmp_m = []\n    tmp_i = []\n    for k in range(n):\n        r = rows[k]\n        cm, cp = _clean(allmz[off[r]:off[r + 1]], allin[off[r]:off[r + 1]], floor, topk, power, ent_weight)\n        tmp_m.append(cm); tmp_i.append(cp)\n        lens[k + 1] = lens[k] + len(cm)\n    om = np.empty(lens[n], np.float32); oi = np.empty(lens[n], np.float32)\n    for k in range(n):\n        om[lens[k]:lens[k + 1]] = tmp_m[k]; oi[lens[k]:lens[k + 1]] = tmp_i[k]\n    return lens, om, oi\n\n\n# ----------------------------------------------------------------------------------------------\n# adducts\n# ----------------------------------------------------------------------------------------------\nMASS = dict(C=12.0, H=1.00782503207, N=14.0030740048, O=15.9949146196, P=30.97376163,\n            S=31.97207100, F=18.99840322, Cl=34.96885268, Br=78.9183371, I=126.904473,\n            Na=22.9897692809, K=38.96370668, Si=27.9769265325, B=11.0093054, Se=79.9165213)\nE = 0.00054857990; PROTON = MASS[\'H\'] - E; H2O = 2 * MASS[\'H\'] + MASS[\'O\']\nNH4 = MASS[\'N\'] + 4 * MASS[\'H\']; FORMATE = MASS[\'C\'] + 2 * MASS[\'H\'] + 2 * MASS[\'O\']\nACETATE = 2 * MASS[\'C\'] + 4 * MASS[\'H\'] + 2 * MASS[\'O\']\nADDUCTS = {\n    "[M+H]+": (1, 1, PROTON), "[M+NH4]+": (1, 1, NH4 - E), "[M+Na]+": (1, 1, MASS[\'Na\'] - E),\n    "[M+K]+": (1, 1, MASS[\'K\'] - E), "[M-H2O+H]+": (1, 1, PROTON - H2O), "[M-2H2O+H]+": (1, 1, PROTON - 2 * H2O),\n    "[M+2H]2+": (1, 2, 2 * PROTON), "[M]+": (1, 1, -E), "[M-H2O]+": (1, 1, -E - H2O),\n    "[M+CH3OH+H]+": (1, 1, PROTON + MASS[\'C\'] + 4 * MASS[\'H\'] + MASS[\'O\']),\n    "[M+CH3CN+H]+": (1, 1, PROTON + 2 * MASS[\'C\'] + 3 * MASS[\'H\'] + MASS[\'N\']),\n    "[M-H]-": (1, 1, -PROTON), "[M-H2O-H]-": (1, 1, -PROTON - H2O), "[M+CH2O2-H]-": (1, 1, FORMATE - PROTON),\n    "[M+C2H4O2-H]-": (1, 1, ACETATE - PROTON), "[M+Cl]-": (1, 1, MASS[\'Cl\'] + E), "[M]-": (1, 1, E),\n    "[M-2H]-": (1, 2, -2 * PROTON), "[M+Na-2H]-": (1, 1, MASS[\'Na\'] - 2 * PROTON),\n    "[2M+H]+": (2, 1, PROTON), "[2M+Na]+": (2, 1, MASS[\'Na\'] - E), "[2M+NH4]+": (2, 1, NH4 - E),\n    "[2M+K]+": (2, 1, MASS[\'K\'] - E), "[2M-H]-": (2, 1, -PROTON), "[2M+CH2O2-H]-": (2, 1, FORMATE - PROTON),\n    "[2M+C2H4O2-H]-": (2, 1, ACETATE - PROTON), "[2M+Na-2H]-": (2, 1, MASS[\'Na\'] - 2 * PROTON),\n    "[3M+H]+": (3, 1, PROTON), "[3M-H]-": (3, 1, -PROTON),\n}\n\n\ndef neutral_mass(mz, adduct):\n    out = np.full(len(mz), np.nan); ad = np.asarray(adduct, dtype=object)\n    for a, (n, z, d) in ADDUCTS.items():\n        m = (ad == a)\n        if m.any(): out[m] = (mz[m] * z - d) / n\n    return out\n\n\n# ----------------------------------------------------------------------------------------------\n# ranking features (31)\n# ----------------------------------------------------------------------------------------------\nN_ANALOG = 80\nP_SIM = 3.0\nN_FEAT = 31\n\n\ndef _rank_norm(x):\n    o = np.argsort(-x); r = np.empty(len(x)); r[o] = np.arange(len(x)); return r / max(1, len(x) - 1)\n\n\ndef _z(x):\n    s = x.std()\n    return (x - x.mean()) / s if s > 1e-9 else np.zeros_like(x)\n\n\ndef rank_features(cand_fp, cand_lib, analog_fp, analog_sim, model_logits=None, frag=None):\n    nc = cand_fp.shape[0]\n    cf = cand_fp.astype(np.float32); cs = cf.sum(1)\n    lv = np.asarray(cand_lib, np.float32)\n    lvmax = float(lv.max()) if nc else 0.0\n    if analog_fp is not None and len(analog_sim):\n        af = analog_fp.astype(np.float32); asum = af.sum(1)\n        inter = cf @ af.T\n        tan = inter / (cs[:, None] + asum[None, :] - inter + 1e-9)\n        w = np.clip(np.asarray(analog_sim, np.float32), 0, None)\n        ap = (tan * (w ** P_SIM)[None, :]).max(1)\n        a1 = (tan * w[None, :]).max(1)\n        best_tan = tan.max(1); top_tan = tan[:, 0]; top_sim = float(w[0])\n        mean_tan = (tan * (w ** P_SIM)[None, :]).sum(1) / ((w ** P_SIM).sum() + 1e-9)\n    else:\n        ap = a1 = best_tan = top_tan = mean_tan = np.zeros(nc, np.float32); top_sim = 0.0\n    apmax = float(ap.max()) if nc else 0.0\n    if model_logits is not None:\n        raw = cf @ np.asarray(model_logits, np.float32)\n        nrm = raw / np.sqrt(np.maximum(cs, 1.0))\n        mfeat = [_z(raw), _rank_norm(raw), raw - raw.max(), _z(nrm), _rank_norm(nrm),\n                 (raw == raw.max()).astype(np.float32)]\n    else:\n        mfeat = [np.zeros(nc, np.float32)] * 6\n    if model_logits is not None and nc:\n        mr = _rank_norm(cf @ np.asarray(model_logits, np.float32))\n        lbest = int(np.argmax(lv)) if lvmax > 0 else -1\n        agree = float(1.0 - mr[lbest]) if lbest >= 0 else 0.0\n        abest = int(np.argmax(ap)) if apmax > 0 else -1\n        agree_a = float(1.0 - mr[abest]) if abest >= 0 else 0.0\n        xfeat = [lv * (1.0 - mr), ap * (1.0 - mr), np.full(nc, agree), np.full(nc, agree_a),\n                 np.full(nc, agree * lvmax), np.full(nc, float(np.corrcoef(lv, -mr)[0, 1]) if lv.std() > 1e-9 else 0.0)]\n    else:\n        xfeat = [np.zeros(nc, np.float32)] * 6\n    if frag is not None:\n        fr = np.asarray(frag, np.float32)\n        ffeat = [fr, _rank_norm(fr), fr - fr.max() if nc else fr, _z(fr)]\n    else:\n        ffeat = [np.zeros(nc, np.float32)] * 4\n    return np.column_stack([\n        lv, _rank_norm(lv), np.full(nc, lvmax), lv - lvmax, (lv > 0).astype(float),\n        ap, _rank_norm(ap), np.full(nc, apmax), ap - apmax,\n        a1, best_tan, top_tan, mean_tan, np.full(nc, top_sim),\n        np.full(nc, np.log(max(nc, 1))),\n        *mfeat, *ffeat, *xfeat,\n    ]).astype(np.float32)\n\n\n# ----------------------------------------------------------------------------------------------\n# MetFrag-lite\n# ----------------------------------------------------------------------------------------------\nAMU = {\'C\': 12.0, \'H\': 1.00782503207, \'N\': 14.0030740048, \'O\': 15.9949146196, \'P\': 30.97376163,\n       \'S\': 31.97207100, \'F\': 18.99840322, \'Cl\': 34.96885268, \'Br\': 78.9183371, \'I\': 126.904473,\n       \'Na\': 22.9897692809, \'K\': 38.96370668, \'Si\': 27.9769265325, \'B\': 11.0093054, \'Se\': 79.9165213}\nH = AMU[\'H\']\n\n\ndef mol_graph(smi):\n    from rdkit import Chem, RDLogger\n    RDLogger.DisableLog(\'rdApp.*\')\n    m = Chem.MolFromSmiles(smi)\n    if m is None: return None\n    n = m.GetNumAtoms()\n    w = np.zeros(n)\n    for a in m.GetAtoms():\n        w[a.GetIdx()] = AMU.get(a.GetSymbol(), 0.0) + a.GetTotalNumHs() * H\n    if (w == 0).any(): return None\n    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in m.GetBonds()]\n    return w, bonds, n\n\n\ndef _components(n, bonds, drop):\n    adj = [[] for _ in range(n)]\n    for i, (a, b) in enumerate(bonds):\n        if i in drop: continue\n        adj[a].append(b); adj[b].append(a)\n    seen = np.zeros(n, bool); comps = []\n    for s in range(n):\n        if seen[s]: continue\n        stack = [s]; seen[s] = True; cur = [s]\n        while stack:\n            u = stack.pop()\n            for v in adj[u]:\n                if not seen[v]: seen[v] = True; stack.append(v); cur.append(v)\n        comps.append(cur)\n    return comps\n\n\ndef fragment_masses(smi, max_breaks=2, max_bonds=34):\n    g = mol_graph(smi)\n    if g is None: return np.zeros(0)\n    w, bonds, n = g\n    nb = len(bonds)\n    if nb == 0 or nb > max_bonds: return np.array([w.sum()])\n    out = {w.sum()}\n    for i in range(nb):\n        for c in _components(n, bonds, {i}):\n            out.add(float(w[c].sum()))\n    if max_breaks >= 2:\n        for i in range(nb):\n            for j in range(i + 1, nb):\n                for c in _components(n, bonds, {i, j}):\n                    out.add(float(w[c].sum()))\n    return np.array(sorted(out))\n\n\ndef frag_masses_safe(smi):\n    try: return fragment_masses(smi)\n    except Exception: return np.zeros(0)\n\n\n# ADDED: charge carriers a fragment may keep, per precursor adduct (prvsiyan only used +-proton)\nCARRIERS = {\n    "[M+H]+": (PROTON,), "[M-H2O+H]+": (PROTON,), "[M-2H2O+H]+": (PROTON,),\n    "[M+NH4]+": (PROTON, NH4 - E), "[M+Na]+": (PROTON, MASS[\'Na\'] - E), "[M+K]+": (PROTON, MASS[\'K\'] - E),\n    "[M-H]-": (-PROTON,), "[M-H2O-H]-": (-PROTON,), "[M+CH2O2-H]-": (-PROTON, FORMATE - PROTON),\n    "[M+Cl]-": (-PROTON, MASS[\'Cl\'] + E),\n}\n\n\ndef explain_score_adduct(frag_mass, peak_mz, peak_int, adduct, tol=0.01, h_shifts=(-2, -1, 0, 1, 2)):\n    if len(frag_mass) == 0 or len(peak_mz) == 0: return 0.0\n    car = CARRIERS.get(adduct, (PROTON,) if "+" in adduct[-2:] else (-PROTON,))\n    ion = np.sort(np.concatenate([frag_mass + dh * H + c for dh in h_shifts for c in car]))\n    w = np.sqrt(np.asarray(peak_int, float)); tot = w.sum()\n    if tot <= 0: return 0.0\n    idx = np.searchsorted(ion, peak_mz)\n    ok = np.zeros(len(peak_mz), bool)\n    for off in (-1, 0):\n        k = np.clip(idx + off, 0, len(ion) - 1)\n        ok |= np.abs(ion[k] - peak_mz) <= tol\n    return float(w[ok].sum() / tot)\n\n\ndef explain_score(frag_mass, peak_mz, peak_int, mode=1.0, tol=0.01, h_shifts=(-2, -1, 0, 1, 2)):\n    if len(frag_mass) == 0 or len(peak_mz) == 0: return 0.0\n    ion = []\n    for dh in h_shifts:\n        ion.append(frag_mass + dh * H + (PROTON if mode > 0 else -PROTON))\n    ion = np.sort(np.concatenate(ion))\n    w = np.sqrt(np.asarray(peak_int, float)); tot = w.sum()\n    if tot <= 0: return 0.0\n    idx = np.searchsorted(ion, peak_mz)\n    ok = np.zeros(len(peak_mz), bool)\n    for off in (-1, 0):\n        k = np.clip(idx + off, 0, len(ion) - 1)\n        ok |= np.abs(ion[k] - peak_mz) <= tol\n    return float(w[ok].sum() / tot)', 'pv_fp.py': '"""Spectrum -> fingerprint model (prvsiyan FPNet), kept apart so CPU worker processes never import torch."""\nimport math\nimport numpy as np\n# ----------------------------------------------------------------------------------------------\n# spectrum -> fingerprint model\n# ----------------------------------------------------------------------------------------------\nimport torch, torch.nn as nn, torch.nn.functional as F\n\nFP_MAX_PEAKS = 128\nADDUCT_LIST = ["[M+H]+", "[M+NH4]+", "[M+Na]+", "[M+K]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M]+",\n               "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+C2H4O2-H]-", "[M+Cl]-", "[M]-",\n               "[M+2H]2+", "[M-2H]-", "[2M+H]+", "[2M+Na]+", "[2M+NH4]+", "[2M-H]-", "[2M+K]+",\n               "[2M+CH2O2-H]-", "[2M+C2H4O2-H]-", "[2M+Na-2H]-", "[M+Na-2H]-", "[M-H2O]+", "<unk>"]\nADDUCT_IX = {a: i for i, a in enumerate(ADDUCT_LIST)}\nINSTR_LIST = ["timsTOF", "Orbitrap", "QTOF", "IT", "other"]\n\n\ndef instr_family(s):\n    if s is None: return 4\n    t = str(s).lower()\n    if \'timstof\' in t: return 0\n    if \'orbitrap\' in t or \'qft\' in t or \'ftms\' in t or \'hybrid ft\' in t or \'itft\' in t or \'exactive\' in t: return 1\n    if \'tof\' in t: return 2\n    if \'trap\' in t or \'qq\' in t: return 3\n    return 4\n\n\ndef prep_peaks(mz, inten, prec_mz, max_peaks=FP_MAX_PEAKS, floor=1e-3, win=50.0, per_win=8):\n    mz = np.asarray(mz, np.float64); it = np.asarray(inten, np.float64)\n    if len(mz) == 0: return np.zeros(0, np.float32), np.zeros(0, np.float32)\n    keep = (mz <= prec_mz + 1.5)\n    mz, it = mz[keep], it[keep]\n    if len(mz) == 0: return np.zeros(0, np.float32), np.zeros(0, np.float32)\n    mx = it.max()\n    if mx <= 0: return np.zeros(0, np.float32), np.zeros(0, np.float32)\n    keep = it >= floor * mx\n    mz, it = mz[keep], it[keep]\n    if len(mz) > max_peaks:\n        order = np.argsort(-it)\n        bucket = (mz // win).astype(np.int64)\n        cnt = {}; sel = []\n        for i in order:\n            b = bucket[i]; c = cnt.get(b, 0)\n            if c < per_win: cnt[b] = c + 1; sel.append(i)\n        sel = np.array(sel)\n        if len(sel) > max_peaks:\n            sel = sel[np.argsort(-it[sel])[:max_peaks]]\n        elif len(sel) < max_peaks:\n            rest = np.array([i for i in order if i not in set(sel.tolist())])\n            need = max_peaks - len(sel)\n            if len(rest): sel = np.concatenate([sel, rest[:need]])\n        mz, it = mz[sel], it[sel]\n    o = np.argsort(mz)\n    mz, it = mz[o], it[o]\n    v = np.sqrt(it / it.max())\n    return mz.astype(np.float32), v.astype(np.float32)\n\n\nclass SinEmb(nn.Module):\n    def __init__(self, dim, lo=-2.0, hi=3.2, power=1.0):\n        super().__init__()\n        n = dim // 2\n        wav = torch.pow(10.0, (hi - lo) * torch.pow(torch.linspace(0, 1, n), power) + lo)\n        self.register_buffer(\'inv\', (2 * math.pi) / wav)\n\n    def forward(self, x):\n        a = x.unsqueeze(-1) * self.inv\n        return torch.cat([torch.sin(a), torch.cos(a)], -1)\n\n\nclass Block(nn.Module):\n    def __init__(self, d, h, drop):\n        super().__init__(); self.h = h\n        self.n1 = nn.LayerNorm(d); self.qkv = nn.Linear(d, 3 * d); self.o = nn.Linear(d, d)\n        self.n2 = nn.LayerNorm(d)\n        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))\n        self.drop = nn.Dropout(drop)\n\n    def forward(self, x, pad):\n        B, N, D = x.shape; y = self.n1(x)\n        q, k, v = self.qkv(y).view(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)\n        m = (~pad)[:, None, None, :]\n        a = F.scaled_dot_product_attention(q, k, v, attn_mask=m)\n        x = x + self.drop(self.o(a.transpose(1, 2).reshape(B, N, D)))\n        return x + self.drop(self.ff(self.n2(x)))\n\n\nclass FPNet(nn.Module):\n    def __init__(self, nbits, d=512, layers=6, heads=8, drop=0.1):\n        super().__init__()\n        self.d = d\n        self.mz_emb = SinEmb(d)\n        self.nl_emb = SinEmb(d)\n        self.pk = nn.Linear(2 * d + 1, d)\n        self.prec_emb = SinEmb(d)\n        self.ad = nn.Embedding(len(ADDUCT_LIST), d)\n        self.ins = nn.Embedding(len(INSTR_LIST), d)\n        self.gl = nn.Linear(d + 3, d)\n        self.blocks = nn.ModuleList([Block(d, heads, drop) for _ in range(layers)])\n        self.norm = nn.LayerNorm(d)\n        self.head = nn.Sequential(nn.Linear(2 * d, 2048), nn.GELU(), nn.Dropout(drop), nn.Linear(2048, nbits))\n\n    def forward(self, mz, it, pad, prec, ad, ins, ce, mode):\n        B, N = mz.shape\n        nl = (prec[:, None] - mz).clamp(min=0)\n        p = self.pk(torch.cat([self.mz_emb(mz), self.nl_emb(nl), it.unsqueeze(-1)], -1))\n        g = self.gl(torch.cat([self.prec_emb(prec),\n                               (ce / 100.0).unsqueeze(-1), mode.unsqueeze(-1),\n                               torch.log1p(prec).unsqueeze(-1) / 10.0], -1)) + self.ad(ad) + self.ins(ins)\n        x = torch.cat([g.unsqueeze(1), p], 1)\n        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=pad.device), pad], 1)\n        for b in self.blocks: x = b(x, pad)\n        x = self.norm(x)\n        cls = x[:, 0]\n        msk = (~pad[:, 1:]).float().unsqueeze(-1)\n        mean = (x[:, 1:] * msk).sum(1) / msk.sum(1).clamp(min=1)\n        return self.head(torch.cat([cls, mean], -1))\n\n\ndef load_fp_models(paths, dev):\n    single, merged = [], []\n    nbits = None\n    for pth in paths:\n        ck = torch.load(pth, map_location=\'cpu\', weights_only=False)\n        net = FPNet(ck[\'nbits\'], d=ck[\'d\'], layers=ck[\'layers\']).to(dev).eval()\n        net.load_state_dict(ck[\'model\'])\n        (merged if \'merged\' in str(pth).replace(\'\\\\\', \'/\').split(\'/\')[-1] else single).append(net)\n        nbits = ck[\'nbits\']\n    return single, merged, nbits\n\n\ndef merge_peaks(specs):\n    """specs: list of (mz, it). All peaks collapsed into one pseudo-spectrum."""\n    specs = [(a, b) for a, b in specs if len(a)]\n    if not specs: return np.zeros(0), np.zeros(0)\n    mz = np.concatenate([np.asarray(a, float) for a, _ in specs])\n    it = np.concatenate([np.asarray(b, float) / max(float(np.asarray(b, float).max()), 1e-9) for _, b in specs])\n    o = np.argsort(mz); mz, it = mz[o], it[o]\n    keep = np.ones(len(mz), bool)\n    for j in range(1, len(mz)):\n        if mz[j] - mz[j - 1] < 0.005:\n            if it[j] >= it[j - 1]: keep[j - 1] = False\n            else: keep[j] = False\n    return mz[keep], it[keep]\n\n\n@torch.no_grad()\ndef logits_batch(P, nets, dev, prec, adduct, instr, ce, mode):\n    """P: list of (mz, it) already prepped; per-row arrays prec/adduct(str)/instr(str)/ce/mode."""\n    keep = [i for i, (a, _) in enumerate(P) if len(a)]\n    if not keep: return None\n    P = [P[i] for i in keep]\n    B = len(P); N = max(len(a) for a, _ in P)\n    mz = np.zeros((B, N), np.float32); it = np.zeros((B, N), np.float32); pad = np.ones((B, N), bool)\n    for i, (a, b) in enumerate(P):\n        mz[i, :len(a)] = a; it[i, :len(b)] = b; pad[i, :len(a)] = False\n    T = lambda x: torch.as_tensor(x, device=dev)\n    args = (T(mz), T(it), T(pad),\n            T(np.asarray(prec, np.float32)[keep]),\n            T(np.array([ADDUCT_IX.get(a, ADDUCT_IX[\'<unk>\']) for a in np.asarray(adduct, object)[keep]])),\n            T(np.array([instr_family(s) for s in np.asarray(instr, object)[keep]])),\n            T(np.asarray(ce, np.float32)[keep]),\n            T(np.asarray(mode, np.float32)[keep]))\n    return np.mean([n(*args).float().mean(0).cpu().numpy() for n in nets], axis=0)\n\n\ndef molecule_logits(models, specs, prec, adduct, instr, ce, mode):\n    """prvsiyan model_logits(): mean of (single-model per-spectrum mean) and (merged-model on merged list).\n    specs: list of (mz, it); prec/adduct/instr/ce/mode: per-spectrum."""\n    single, merged, dev = models\n    out = []\n    if single:\n        P = [prep_peaks(a, b, p) for (a, b), p in zip(specs, prec)]\n        za = logits_batch(P, single, dev, prec, adduct, instr, ce, mode)\n        if za is not None: out.append(za)\n    if merged:\n        mz, it = merge_peaks(specs)\n        pm = float(np.median(prec))\n        P = [prep_peaks(mz, it, pm)]\n        zb = logits_batch(P, merged, dev, [pm], [adduct[0]], [instr[0]], [25.0], [float(np.mean(mode))])\n        if zb is not None: out.append(zb)\n    return np.mean(out, axis=0) if out else None', 'casmi_engine.py': '"""End-to-end inference (Kaggle notebook body). Mirrors e02_channels.py + e05_rank.py feature blocks exactly,\nbut reads train.parquet / test.parquet directly. Runs locally too (set CASMI_LOCAL=1).\n\nStages: library -> candidate pool -> index -> per-molecule channels -> MetFrag-lite -> features -> ranker -> submission\n"""\nimport os, sys, glob, time, pickle, math\nos.environ.setdefault("OPENBLAS_NUM_THREADS", "1")\nimport numpy as np, pandas as pd, pyarrow.parquet as pq, pyarrow as pa\nimport pv\nfrom pv import CFG\nimport re as _re\n_MONO = dict(C=12.0, H=1.00782503207, N=14.0030740048, O=15.9949146196, S=31.97207100, P=30.97376163,\n             Cl=34.96885268, Br=78.9183371, F=18.99840322, I=126.904473, Si=27.9769265325, Se=79.9165213,\n             Na=22.9897692809, K=38.96370668, B=11.0093054, As=74.9215965, Fe=55.9349375, D=2.0141017778)\n_TOK = _re.compile(r"([A-Z][a-z]?)(\\d*)")\n\n\ndef formula_mass(f):\n    """ADDED: neutral monoisotopic mass by arithmetic on molecular_formula (prvsiyan fix; immune to\n    riken\'s 0.005 Da precursor precision and gnps adduct mislabels). NaN if an element is untabulated."""\n    if not isinstance(f, str) or not f: return np.nan\n    m = 0.0\n    for el, n in _TOK.findall(f):\n        if el not in _MONO: return np.nan\n        m += _MONO[el] * (int(n) if n else 1)\n    return m\n\nPOOL = None\n\n\nclass RANK:\n    W_A = (0.35, 0.55)      # weight on class-1 simulation rows; two priors averaged\n    SEEDS = (0, 1)\n    GBM = dict(max_depth=6, max_iter=500, learning_rate=0.03, min_samples_leaf=80, l2_regularization=1.0)\n\nT0 = time.time()\nLOCAL = os.environ.get("CASMI_LOCAL") == "1"\nROOTS = [r"C:\\Users\\HW-LEE\\Desktop\\CASMI"] if LOCAL else ["/kaggle/input"]\n\n\ndef find(name):\n    for root in ROOTS:\n        hits = glob.glob(os.path.join(root, "**", name), recursive=True)\n        if hits: return sorted(hits, key=len)[0]\n    raise FileNotFoundError(name)\n\n\ndef log(msg):\n    print(f"[{time.time()-T0:6.0f}s] {msg}", flush=True)\n\n\n# ---------------------------------------------------------------------------------------------\n# library\n# ---------------------------------------------------------------------------------------------\ndef load_library(path):\n    """Row group by row group, peaks straight to float32: peak RAM stays near the final ~3.5 GB."""\n    f = pq.ParquetFile(path)\n    n_rows = f.metadata.num_rows\n    npk = 0\n    for i in range(f.num_row_groups):\n        c = f.read_row_group(i, columns=["ms2_mzs"]).column(0).combine_chunks()\n        npk += len(c.values)\n    off = np.zeros(n_rows + 1, np.int64)\n    allmz = np.empty(npk, np.float32); allin = np.empty(npk, np.float32)\n    prec, add, pol, ik, smi = [], [], [], [], []\n    fo, tims = [], []\n    r0 = p0 = 0\n    for i in range(f.num_row_groups):\n        t = f.read_row_group(i, columns=["inchikey14", "normalized_smiles", "adduct", "precursor_mz", "ionization_mode",\n                                         "ms2_mzs", "ms2_normalized_intensities", "molecular_formula", "instrument_type"])\n        mzc = t.column("ms2_mzs").combine_chunks(); itc = t.column("ms2_normalized_intensities").combine_chunks()\n        o = mzc.offsets.to_numpy().astype(np.int64)\n        n = len(o) - 1; k = int(o[-1] - o[0])\n        allmz[p0:p0 + k] = mzc.values.to_numpy(zero_copy_only=False)[o[0]:o[-1]]\n        allin[p0:p0 + k] = itc.values.to_numpy(zero_copy_only=False)[o[0]:o[-1]]\n        off[r0 + 1:r0 + n + 1] = p0 + (o[1:] - o[0])\n        prec.append(t.column("precursor_mz").to_numpy(zero_copy_only=False).astype(np.float64))\n        add += t.column("adduct").cast(pa.string()).to_pylist()\n        pol.append(np.array(t.column("ionization_mode").cast(pa.string()).to_pylist(), dtype=object) == "positive")\n        ik += t.column("inchikey14").cast(pa.string()).to_pylist()\n        smi += t.column("normalized_smiles").cast(pa.string()).to_pylist()\n        fo += t.column("molecular_formula").cast(pa.string()).to_pylist()\n        tims.append(np.array([isinstance(x, str) and x.lower().replace("-", "").replace(" ", "") == "timstof"\n                              for x in t.column("instrument_type").cast(pa.string()).to_pylist()]))\n        r0 += n; p0 += k\n        del t, mzc, itc\n    prec = np.concatenate(prec); add = np.asarray(add, dtype=object)\n    pol = np.where(np.concatenate(pol), 1, -1).astype(np.int8)\n    nmp = pv.neutral_mass(prec, add)\n    _fm = {x: formula_mass(x) for x in set(v for v in fo if isinstance(v, str))}\n    nmf = np.array([_fm.get(x, np.nan) if isinstance(x, str) else np.nan for x in fo])\n    nm = np.where(np.isfinite(nmf), nmf, nmp)\n    tims = np.concatenate(tims)\n    log(f"library mass index: formula {np.isfinite(nmf).mean():.1%}, timsTOF rows {tims.mean():.1%}")\n    del fo\n    return dict(off=off, mz=allmz, it=allin, prec=prec, nm=nm, pol=pol, tims=tims,\n                ik=np.asarray(ik, dtype=object), smi=np.asarray(smi, dtype=object))\n\n\n# ---------------------------------------------------------------------------------------------\n# candidate pool = COCONUT (prvsiyan fingerprints) U training structures (fingerprinted here)\n# ---------------------------------------------------------------------------------------------\n_g = {}\n\n\ndef _fp_init():\n    from rdkit import RDLogger\n    from rdkit.Chem import rdFingerprintGenerator\n    RDLogger.DisableLog("rdApp.*")\n    _g["bits"] = np.load(find("fp_bits.npy"))\n    _g["m2"] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)\n    _g["m3"] = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096)\n    _g["rk"] = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048, maxPath=6)\n\n\ndef fp_and_mass(smi):\n    from rdkit import Chem\n    from rdkit.Chem import MACCSkeys\n    from rdkit.Chem.Descriptors import ExactMolWt\n    if not _g: _fp_init()\n    m = Chem.MolFromSmiles(smi)\n    if m is None: return None\n    try:\n        fp = np.concatenate([_g["m2"].GetFingerprintAsNumPy(m).astype(np.uint8),\n                             _g["m3"].GetFingerprintAsNumPy(m).astype(np.uint8),\n                             _g["rk"].GetFingerprintAsNumPy(m).astype(np.uint8),\n                             np.array(MACCSkeys.GenMACCSKeys(m), dtype=np.uint8)])[_g["bits"]]\n        return np.packbits(fp), float(ExactMolWt(m))\n    except Exception:\n        return None\n\n\ndef canon_key(smi):\n    from rdkit import Chem, RDLogger\n    from rdkit.Chem.MolStandardize import rdMolStandardize\n    RDLogger.DisableLog("rdApp.*")\n    if "te" not in _g: _g["te"] = rdMolStandardize.TautomerEnumerator()\n    try:\n        m = Chem.MolFromSmiles(smi)\n        return Chem.MolToInchiKey(_g["te"].Canonicalize(m))[:14] if m is not None else None\n    except Exception:\n        return None\n\n\ndef build_pool(L, workers):\n    from multiprocessing import Pool as MPool\n    d = os.path.dirname(find("coco_fp.npy"))\n    cm = pickle.load(open(os.path.join(d, "coco_meta.pkl"), "rb"))\n    co_fp = np.load(os.path.join(d, "coco_fp.npy")); co_mass = np.load(os.path.join(d, "coco_mass.npy"))\n    co_keys = np.asarray(cm["keys"], dtype=object); co_smi = np.asarray(cm["smiles"], dtype=object)\n    # ADDED: ChEBI + LIPID MAPS (prvsiyan/chebi-lipidmaps-casmi26), same 6,930-bit packed fingerprints\n    bd = os.path.dirname(find("bio_fp.npy")); bm = pickle.load(open(os.path.join(bd, "bio_meta.pkl"), "rb"))\n    bkeys = np.asarray(bm["keys"], dtype=object); bnew = ~pd.Series(bkeys).isin(set(co_keys)).values\n    co_fp = np.vstack([co_fp, np.load(os.path.join(bd, "bio_fp.npy"))[bnew]])\n    co_mass = np.concatenate([co_mass, np.load(os.path.join(bd, "bio_mass.npy"))[bnew]])\n    co_keys = np.concatenate([co_keys, bkeys[bnew]])\n    co_smi = np.concatenate([co_smi, np.asarray(bm["smiles"], dtype=object)[bnew]])\n    log(f"+ ChEBI/LIPID MAPS {int(bnew.sum()):,} new structures")\n    tr = pd.DataFrame({"ik": L["ik"], "smi": L["smi"]}).dropna().drop_duplicates("ik")\n    tr = tr[~tr.ik.isin(set(co_keys))]\n    log(f"COCONUT {len(co_keys):,}; training structures to fingerprint {len(tr):,}")\n    with MPool(workers) as mp:\n        res = mp.map(fp_and_mass, list(tr.smi), chunksize=500)\n    ok = np.array([r is not None for r in res])\n    tr_fp = np.stack([r[0] for r in res if r is not None]); tr_mass = np.array([r[1] for r in res if r is not None])\n    fp = np.vstack([co_fp, tr_fp]); mass = np.concatenate([co_mass, tr_mass])\n    keys = np.concatenate([co_keys, tr.ik.values[ok]]); smis = np.concatenate([co_smi, tr.smi.values[ok]])\n    good = np.isfinite(mass)\n    o = np.argsort(np.where(good, mass, 1e18), kind="mergesort")[: good.sum()]\n    P = dict(fp=fp[o], mass=mass[o], keys=keys[o], smiles=smis[o])\n    P["k2i"] = pd.Series(np.arange(len(o)), index=P["keys"]); P["k2i"] = P["k2i"][~P["k2i"].index.duplicated()]\n    log(f"pool {len(o):,} structures")\n    return P\n\n\ndef pool_fps(idx):\n    return np.unpackbits(np.asarray(POOL["fp"][np.asarray(idx, np.int64)]), axis=1)[:, :6930]\n\n\ndef pool_window(t, ppm):\n    a = np.searchsorted(POOL["mass"], t * (1 - ppm / 1e6), "left")\n    b = np.searchsorted(POOL["mass"], t * (1 + ppm / 1e6), "right")\n    return np.arange(a, b)\n\n\n# ---------------------------------------------------------------------------------------------\n# index: neutral-mass sorted library rows + cleaned representatives (all / positive / negative)\n# ---------------------------------------------------------------------------------------------\ndef _reps(L, rows):\n    npk = np.diff(L["off"])[rows]\n    df = pd.DataFrame({"row": rows, "p": L["row_p"][rows], "npk": npk, "tims": L["tims"][rows]})\n    # ADDED: prefer the test instrument (timsTOF) representative, then the richest spectrum\n    df = df.sort_values(["p", "tims", "npk", "row"], ascending=[True, False, False, True]).drop_duplicates("p")\n    rep = df.row.values; rep_nm = L["nm"][rep]\n    o = np.argsort(rep_nm, kind="mergesort"); rep = rep[o]\n    roff, rmz, rit = pv.clean_store(rep, L["off"], L["mz"], L["it"], CFG.INT_FLOOR, CFG.MAX_PEAKS, CFG.INT_POWER, CFG.ENT_WEIGHT)\n    return dict(rep=rep, rep_p=L["row_p"][rep], rep_nm=L["nm"][rep], roff=roff, rmz=rmz, rit=rit)\n\n\ndef build_index(L):\n    ok = np.isfinite(L["nm"]) & (L["row_p"] >= 0)\n    rows = np.where(ok)[0]\n    o = np.argsort(L["nm"][rows], kind="mergesort")\n    I = dict(lib_rows=rows[o], lib_nm=L["nm"][rows[o]])\n    I["all"] = _reps(L, rows)\n    I["pos"] = _reps(L, rows[L["pol"][rows] == 1])\n    I["neg"] = _reps(L, rows[L["pol"][rows] == -1])\n    log(f"index: {len(rows):,} library rows; representatives {len(I[\'all\'][\'rep\']):,}")\n    return I\n\n\n# ---------------------------------------------------------------------------------------------\n# per-molecule channels (identical to e02_channels.molecule_channels)\n# ---------------------------------------------------------------------------------------------\ndef clean(mz, it):\n    return pv._clean(np.asarray(mz, np.float32), np.asarray(it, np.float32),\n                     CFG.INT_FLOOR, CFG.MAX_PEAKS, CFG.INT_POWER, CFG.ENT_WEIGHT)\n\n\ndef analog_search(R, Q, target):\n    lo = np.searchsorted(R["rep_nm"], target - CFG.ANALOG_WIN, "left")\n    hi = np.searchsorted(R["rep_nm"], target + CFG.ANALOG_WIN, "right")\n    asim = np.zeros(hi - lo, np.float32)\n    if hi > lo and Q:\n        shift = (target - R["rep_nm"][lo:hi]).astype(np.float32)\n        for qm, qp in Q:\n            asim = np.maximum(asim, pv.search_shift_pre(qm, qp, lo, hi, R["roff"], R["rmz"], R["rit"], CFG.MZ_TOL, shift))\n    return R["rep_p"][lo:hi], asim\n\n\ndef top_analogs(p, s):\n    if len(p) == 0: return []\n    df = pd.DataFrame({"p": p, "s": s}).groupby("p", sort=False).s.max().sort_values(ascending=False, kind="mergesort")\n    return list(zip(df.index[:CFG.N_ANALOG].astype(int), df.values[:CFG.N_ANALOG].astype(float)))\n\n\ndef molecule_channels(L, I, specs, precs, pols, target):\n    Q = [clean(a, b) for a, b in specs]\n    keep = [i for i, (a, _) in enumerate(Q) if len(a)]\n    Q = [Q[i] for i in keep]; precs = np.asarray(precs)[keep]; pols = np.asarray(pols)[keep]\n    tol = target * CFG.PPM_WIN / 1e6\n    lo = np.searchsorted(I["lib_nm"], target - tol, "left"); hi = np.searchsorted(I["lib_nm"], target + tol, "right")\n    crow = I["lib_rows"][lo:hi]\n    u, inv = np.unique(L["row_p"][crow], return_inverse=True)\n    M = np.zeros((max(len(Q), 1), len(u)), np.float32); MS = np.zeros_like(M)\n    for j, (qm, qp) in enumerate(Q):\n        if len(crow) == 0: break\n        s = pv.search(qm, qp, crow, L["off"], L["mz"], L["it"], CFG.MZ_TOL, CFG.INT_FLOOR, CFG.MAX_PEAKS,\n                      CFG.INT_POWER, CFG.ENT_WEIGHT)\n        np.maximum.at(M[j], inv, s)\n        sh = (precs[j] - L["prec"][crow]).astype(np.float32)\n        s2 = pv.search_shift_rows(qm, qp, crow, L["off"], L["mz"], L["it"], CFG.MZ_TOL, CFG.INT_FLOOR, CFG.MAX_PEAKS,\n                                  CFG.INT_POWER, CFG.ENT_WEIGHT, sh)\n        np.maximum.at(MS[j], inv, s2)\n    cnt = np.bincount(inv, minlength=len(u)).astype(np.float32)\n    z = np.zeros(0, np.float32)\n    lib = (u, M.max(0) if len(u) else z, M.mean(0) if len(u) else z, MS.max(0) if len(u) else z, cnt)\n    p, s = analog_search(I["all"], Q, target)\n    ana = top_analogs(p, s)\n    ps, ss = [], []\n    for sign, name in ((1, "pos"), (-1, "neg")):\n        QQ = [q for q, pl in zip(Q, pols) if pl == sign]\n        if QQ:\n            p, s = analog_search(I[name], QQ, target); ps.append(p); ss.append(s)\n    anapol = top_analogs(np.concatenate(ps), np.concatenate(ss)) if ps else []\n    return lib, ana, anapol\n\n\ndef parse_ce(v):\n    try:\n        a = np.abs(np.atleast_1d(np.asarray(v, float)))\n        return float(a.mean()) if len(a) else 25.0\n    except Exception:\n        return 25.0\n\n\n\n\n# ---------------------------------------------------------------------------------------------\n# ranking features: prvsiyan\'s 31 + our blocks (identical to e05_rank.py BLOCKS)\n# ---------------------------------------------------------------------------------------------\ndef _rel(v):\n    v = np.asarray(v, np.float32)\n    return [v, pv._rank_norm(v).astype(np.float32), v - (v.max() if len(v) else 0.0)]\n\n\ndef _analog_feats(cfp, ana):\n    nc = len(cfp)\n    if not ana: return np.zeros((nc, 5), np.float32)\n    afp = pool_fps([p for p, _ in ana]).astype(np.float32); cf = cfp.astype(np.float32)\n    inter = cf @ afp.T\n    tan = inter / (cf.sum(1)[:, None] + afp.sum(1)[None, :] - inter + 1e-9)\n    w = np.clip(np.array([s for _, s in ana], np.float32), 0, None)\n    ap = (tan * (w ** 3)[None, :]).max(1)\n    ap6 = (tan * (w ** 6)[None, :]).max(1)\n    return np.column_stack(_rel(ap) + [ap6, np.full(nc, w[0])]).astype(np.float32)\n\n\ndef blk_base(r, cfp):\n    ana = r["ana"]\n    afp = pool_fps([p for p, _ in ana]) if ana else None\n    sims = np.array([s for _, s in ana], np.float32)\n    return pv.rank_features(cfp, r["lib"], afp, sims, r["zlog"], r["frag"])\n\n\ndef blk_mass(r, cfp):\n    ppm = (POOL["mass"][r["cand"]] - r["target"]) / r["target"] * 1e6\n    return np.column_stack([ppm, np.abs(ppm), np.abs(ppm + 1.5)]).astype(np.float32)\n\n\ndef blk_libx(r, cfp):\n    cnt = np.log1p(r["lib_cnt"])\n    return np.column_stack(_rel(r["lib_mean"]) + _rel(r["libsh"]) + [cnt, cnt - cnt.max()]).astype(np.float32)\n\n\ndef blk_anapol(r, cfp):\n    return _analog_feats(cfp, r["anapol"])\n\n\ndef blk_fragx(r, cfp):\n    return np.column_stack(_rel(r["frag_ad"]) + _rel(r["frag_mean"]) + [r["frag_pol"]]).astype(np.float32)\n\n\nBLOCKS = {"base": blk_base, "mass": blk_mass, "libx": blk_libx, "anapol": blk_anapol, "fragx": blk_fragx}\n\n\n# ---------------------------------------------------------------------------------------------\n# run\n# ---------------------------------------------------------------------------------------------\ndef compute_channels(L, I, models, te):\n    mols = list(te.groupby("molecule_id", sort=True))\n    recs = []\n    for gi, (mid, sub) in enumerate(mols):\n        specs = []\n        for r in sub.itertuples():\n            a_ = np.asarray(r.ms2_mzs, np.float32); b_ = np.asarray(r.ms2_normalized_intensities, np.float32)\n            k_ = a_ <= float(r.precursor_mz) + 2.0\n            a_, b_ = a_[k_], b_[k_]\n            specs.append((a_, b_ / b_.max() if len(b_) and b_.max() > 0 else b_))\n        nms = pv.neutral_mass(sub.precursor_mz.values.astype(np.float64), sub.adduct.astype(str).values)\n        nms = nms[np.isfinite(nms)]\n        rec = dict(mid=mid, cand=np.zeros(0, np.int64))\n        if len(nms):\n            target = float(np.median(nms))\n            modes = np.where(sub.ionization_mode.astype(str).values == "positive", 1.0, -1.0)\n            lib, ana, anapol = molecule_channels(L, I, specs, sub.precursor_mz.values.astype(np.float64), modes, target)\n            cand = pool_window(target, CFG.PPM_WIN)\n            if len(cand) == 0: cand = pool_window(target, CFG.PPM_FALLBACK)\n            ces = np.array([parse_ce(v) for v in sub.collision_energy_ev.values], np.float32)\n            import pv_fp\n            zlog = pv_fp.molecule_logits(models, specs, sub.precursor_mz.values.astype(np.float32),\n                                         list(sub.adduct.astype(str).values), list(sub.instrument_type.astype(str).values),\n                                         ces, modes)\n            u, lmax, lmean, lsh, lcnt = lib\n            pos = {int(x): i for i, x in enumerate(u)}\n            ci = np.array([pos.get(int(c), -1) for c in cand], np.int64); has = ci >= 0\n            rec.update(target=target, cand=cand, zlog=None if zlog is None else zlog.astype(np.float32), specs=specs,\n                       mode=float(np.mean(modes)), modes=modes, adducts=list(sub.adduct.astype(str).values),\n                       ana=ana, anapol=anapol)\n            for nm_, arr in (("lib", lmax), ("lib_mean", lmean), ("libsh", lsh), ("lib_cnt", lcnt)):\n                v = np.zeros(len(cand), np.float32); v[has] = arr[ci[has]]; rec[nm_] = v\n        recs.append(rec)\n        if gi % 50 == 0: log(f"  channels {gi}/{len(mols)}")\n    return mols, recs\n\n\ndef compute_frag(recs, workers):\n    from multiprocessing import Pool as MPool\n    uc = np.unique(np.concatenate([r["cand"] for r in recs]))\n    log(f"MetFrag-lite on {len(uc):,} candidates")\n    with MPool(workers) as mp:\n        fr = mp.map(pv.frag_masses_safe, list(POOL["smiles"][uc]), chunksize=16)\n    fmap = dict(zip(uc.tolist(), fr))\n    for r in recs:\n        if not len(r["cand"]): continue\n        peaks = []\n        for a_, b_ in r.pop("specs"):\n            m2, i2 = pv._clean(a_, b_, CFG.INT_FLOOR, CFG.MAX_PEAKS, 1.0, False)\n            peaks.append((np.asarray(m2, float), np.asarray(i2, float)))\n        F1 = np.zeros((len(r["cand"]), max(len(peaks), 1)), np.float32); F2 = np.zeros_like(F1); F3 = np.zeros_like(F1)\n        for j, c in enumerate(r["cand"]):\n            fm = fmap[int(c)]\n            for k, (x, y) in enumerate(peaks):\n                F1[j, k] = pv.explain_score(fm, x, y, mode=r["mode"], tol=CFG.MZ_TOL)\n                F2[j, k] = pv.explain_score_adduct(fm, x, y, r["adducts"][k], tol=CFG.MZ_TOL)\n                F3[j, k] = pv.explain_score(fm, x, y, mode=r["modes"][k], tol=CFG.MZ_TOL)\n        r["frag"] = F1.max(1); r["frag_ad"] = F2.max(1); r["frag_mean"] = F3.mean(1); r["frag_pol"] = F3.max(1)\n\n\ndef _hgb(X, Y, W, seed, gbm):\n    from sklearn.ensemble import HistGradientBoostingClassifier\n    m = HistGradientBoostingClassifier(random_state=seed, **gbm); m.fit(X, Y, sample_weight=W)\n    return m\n\n\ndef fit_rankers(rank_train_path):\n    """Our ranker: simulation rows from 7 query sets (S = 0 class-1 sim, 1 = class-2 sim)."""\n    z = np.load(rank_train_path, allow_pickle=True)\n    X, Y, S = z["X"], z["Y"], z["S"]\n    rankers = [_hgb(X, Y, np.where(S == 0, wA, 1.0 - wA), sd, RANK.GBM) for wA in RANK.W_A for sd in RANK.SEEDS]\n    log(f"our ranker: {len(rankers)} GBMs on {X.shape[0]:,} rows x {X.shape[1]} features")\n    return rankers, [str(b) for b in z["blocks"]]\n\n\ndef fit_pv_rankers(pv_rank_path, priors=(0.30, 0.60), seeds=(0, 1, 2, 3)):\n    """prvsiyan\'s ranker, exactly as in his notebook: shipped rank_train.npz (M = 0 class-1 sim)."""\n    z = np.load(pv_rank_path)\n    rankers = [_hgb(z["X"], z["Y"], np.where(z["M"] == 0, w1, 1.0 - w1), sd, CFG.GBM) for w1 in priors for sd in seeds]\n    log(f"prvsiyan ranker: {len(rankers)} GBMs on {z[\'X\'].shape[0]:,} rows x {z[\'X\'].shape[1]} features")\n    return rankers, z["X"].shape[1]\n\n\ndef score_molecules(recs, rankers, blocks, use_fp):\n    out = {}\n    for r in recs:\n        if not len(r["cand"]): continue\n        rr = r if use_fp else dict(r, zlog=None)\n        cfp = pool_fps(r["cand"])\n        Xm = np.hstack([BLOCKS[b](rr, cfp) for b in blocks]).astype(np.float32)\n        out[r["mid"]] = np.mean([m.predict_proba(Xm)[:, 1] for m in rankers], axis=0)\n    return out\n\n\ndef blend_scores(a, b, wa):\n    """Within-molecule rank blend (both inputs are per-candidate probabilities)."""\n    out = {}\n    for mid in a:\n        ra = 1.0 - pv._rank_norm(a[mid]); rb = 1.0 - pv._rank_norm(b[mid])\n        out[mid] = wa * ra + (1.0 - wa) * rb + 1e-6 * a[mid]\n    return out\n\n\ndef make_submissions(mols, recs, score_sets, sample_path, workers, topn=25):\n    """score_sets: {name: {mid: scores}} -> {name: submission DataFrame}; one canonicalisation pass for all."""\n    from multiprocessing import Pool as MPool\n    cand = {r["mid"]: r["cand"] for r in recs if len(r["cand"])}\n    ordered = {n: {mid: cand[mid][np.argsort(-sc, kind="mergesort")][:topn + 15] for mid, sc in S.items()}\n               for n, S in score_sets.items()}\n    allc = [v for o in ordered.values() for v in o.values()]\n    short = np.unique(np.concatenate(allc)) if allc else np.zeros(0, np.int64)\n    with MPool(workers) as mp:\n        ck = mp.map(canon_key, list(POOL["smiles"][short]), chunksize=64)\n    ckey = dict(zip(short.tolist(), ck))\n    samp = pd.read_csv(sample_path)\n    subs = {}\n    for n, o in ordered.items():\n        rows = []\n        for mid, _ in mols:\n            out, seen = [], set()\n            for c in o.get(mid, []):\n                k = ckey.get(int(c)) or POOL["keys"][c]\n                if k in seen: continue\n                seen.add(k); out.append(POOL["smiles"][c])\n                if len(out) == topn: break\n            while len(out) < topn:\n                out.append("CCO")\n            rows.append((mid, ";".join(out[:topn])))\n        sub = samp[["molecule_id"]].merge(pd.DataFrame(rows, columns=["molecule_id", "smiles"]), on="molecule_id", how="left")\n        sub["smiles"] = sub["smiles"].fillna("CCO")\n        assert len(sub) == len(samp) and sub.molecule_id.duplicated().sum() == 0 and sub.smiles.isnull().sum() == 0\n        assert (sub.smiles.str.split(";").map(len) <= topn).all()\n        subs[n] = sub\n    return subs\n\n\ndef main(test_path, train_path, sample_path, our_rank_path, pv_rank_path, fp_model_paths, workers=4, limit=0, w_pv=0.88):\n    global POOL\n    import torch\n    import pv_fp\n    L = load_library(train_path); log(f"library {len(L[\'prec\']):,} spectra")\n    POOL = build_pool(L, workers)\n    L["row_p"] = POOL["k2i"].reindex(L["ik"]).fillna(-1).values.astype(np.int64)\n    del L["ik"], L["smi"]\n    I = build_index(L)\n    dev = "cuda" if torch.cuda.is_available() else "cpu"\n    single, merged, _ = pv_fp.load_fp_models(fp_model_paths, dev)\n    log(f"fp models: {len(single)} single + {len(merged)} merged on {dev}")\n    te = pq.read_table(test_path).to_pandas()\n    if limit:\n        keep = sorted(te.molecule_id.unique())[:limit]; te = te[te.molecule_id.isin(keep)]\n    log(f"test: {len(te):,} spectra / {te.molecule_id.nunique():,} molecules")\n    mols, recs = compute_channels(L, I, (single, merged, dev), te)\n    del L, I\n    compute_frag(recs, workers)\n    ours, blocks = fit_rankers(our_rank_path)\n    s_ours = score_molecules(recs, ours, blocks, use_fp=False)\n    del ours\n    pvr, nfeat = fit_pv_rankers(pv_rank_path)\n    s_pv = score_molecules(recs, pvr, ["base"], use_fp=True)\n    del pvr\n    subs = make_submissions(mols, recs, {"blend": blend_scores(s_pv, s_ours, w_pv), "pv": s_pv, "ours": s_ours},\n                            sample_path, workers)\n    log("submissions ready")\n    return subs, recs, {"pv": s_pv, "ours": s_ours}\n'}
ENG_FILES = ENG_PATCH(ENG_FILES)   # v45: optional pair-LambdaRank model in the engine (see c05b)
for _n, _src in ENG_FILES.items():
    open(os.path.join(ENG_DIR, _n), 'w').write(_src)
open(os.path.join(ENG_DIR, 'eng_runner.py'), 'w').write('"""Our engine (two-ranker, BIO + AFIX) -> {molecule_id: {smiles: [...], keys: [...]}} (blend order, top 40)."""\nimport os, sys, json, time\nimport numpy as np\nif __name__ == \'__main__\':\n    here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)\n    test, train, sample, out = sys.argv[1:5]\n    import casmi_engine as E\n    _orig_find = E.find\n    def _find(n):                                  # v4g ships its own fp_bits.npy (10,226 bits): take prvsiyan\'s 6,930\n        if n == \'fp_bits.npy\':\n            return os.path.join(os.path.dirname(_orig_find(\'coco_fp.npy\')), \'fp_bits.npy\')\n        return _orig_find(n)\n    E.find = _find\n    E.RANK.W_A = (0.35, 0.55); E.RANK.SEEDS = (0, 1); E.CFG.N_ANALOG = 200\n    import glob\n    fp_models = sorted(p for p in glob.glob(\'/kaggle/input/**/fp_*.pt\', recursive=True) if \'casmi26-fp-models-v2\' in p)\n    print(\'engine fp models\', fp_models, flush=True)\n    T0 = time.time()\n    subs, recs, S = E.main(test, train, sample, E.find(\'sim_rank_rows_nofp.npz\'), E.find(\'rank_train.npz\'), fp_models,\n                           workers=os.cpu_count(), w_pv=0.88)\n    bl = E.blend_scores(S[\'pv\'], S[\'ours\'], 0.88)\n    res = {}\n    for r in recs:\n        mid = r[\'mid\']\n        if mid not in bl:\n            continue\n        order = np.argsort(-bl[mid], kind=\'mergesort\')[:80]\n        smis, keys, seen = [], [], set()\n        for c in r[\'cand\'][order]:\n            s = E.POOL[\'smiles\'][c]; k = E.canon_key(s)\n            if k is None or k in seen:\n                continue\n            seen.add(k); smis.append(s); keys.append(k)\n            if len(smis) >= 40:\n                break\n        res[str(mid)] = dict(smiles=smis, keys=keys)\n    json.dump(res, open(out, \'w\'))\n    print(\'engine lists\', len(res), f\'{time.time()-T0:.0f}s\', flush=True)\n')
open(os.path.join(ENG_DIR, 'eng_runner.py'), 'w').write(ENG_RUNNER_V45)   # v45: runner with optional pair tail
ENG = {}
try:
    _t0 = time.time()
    rr = subprocess.run([sys.executable, os.path.join(ENG_DIR, 'eng_runner.py'), os.path.join(COMP, 'test.parquet'),
                         os.path.join(COMP, 'train.parquet'), os.path.join(COMP, 'sample_submission.csv'),
                         '/kaggle/working/eng_lists.json'], capture_output=True, text=True, timeout=4 * 3600, cwd=ENG_DIR)
    print(rr.stdout[-3000:]); print(rr.stderr[-3000:])
    ENG = json.load(open('/kaggle/working/eng_lists.json'))
    print('engine lists', len(ENG), f'{time.time()-_t0:.0f}s')
except Exception as e:
    print('ENGINE FAILED -> v4g lists kept:', repr(e))


# ===== part 6 of 22 =====
V17_PATCH = "\n\n# ---- v17 patch: popularity prior (log1p SID + log1p PMID from PubChem, mapped onto this store by stereo-stripped SMILES) ----\n_VD = os.environ.get('CASMI_VEND_DIR', ''); _VW = [float(x) for x in os.environ.get('CASMI_VEND_W', '0,0,0,0').split(',')]\n_POP_DIR = os.environ.get('CASMI_POP_DIR'); _POP_LAM = float(os.environ.get('CASMI_POP_LAM', '0')); _POP_UNION = int(os.environ.get('CASMI_POP_UNION', '0'))\n_init_worker0 = init_worker\n\n\ndef init_worker(pc_dir, bits_path, pool_meta_path, code_dir=None):\n    _init_worker0(pc_dir, bits_path, pool_meta_path, code_dir)\n    if _POP_DIR:\n        _W['ls'] = np.load(os.path.join(_POP_DIR, 'pc_lsid.npy'), mmap_mode='r')\n        _W['lp'] = np.load(os.path.join(_POP_DIR, 'pc_lpmid.npy'), mmap_mode='r')\n    if _VD and any(_VW):\n        _W['vf'] = np.load(os.path.join(_VD, 'pc_vflags.npy'), mmap_mode='r')\n        _W['nv'] = np.load(os.path.join(_VD, 'pc_nvend.npy'), mmap_mode='r')\n\n\ndef probe_one(task):\n    mid, target, z = task\n    t0 = time.time()\n    chem = _W['chem']; Chem = _W['Chem']; gen = _W['ecfp4']\n    tol = float(target) * PPM * 1e-6\n    a0 = int(np.searchsorted(_W['mass'], float(target) - tol, 'left'))\n    smis = _window(float(target))\n    n = len(smis)\n    diag = dict(molecule_id=mid, n_window=n, n_pass1=0, n_pass2=0, n_keyed=0, n_in_pool=0, n_listed=0, fz_top=None)\n    if n == 0:\n        diag['secs'] = time.time() - t0\n        return mid, [], [], [], diag\n    raw_e = _W['raw_e']; z_e = z[_W['sel_e']].astype(np.float32)\n    E = np.zeros((n, len(raw_e)), np.float32); ok = np.zeros(n, bool)\n    for i, s in enumerate(smis):\n        m = Chem.MolFromSmiles(s)\n        if m is None:\n            continue\n        E[i] = gen.GetFingerprintAsNumPy(m)[raw_e]; ok[i] = True\n    sc1 = E @ z_e\n    sc1[~ok] = -np.inf\n    n1 = min(PC_N1, int(ok.sum()))\n    diag['n_pass1'] = n1\n    if n1 == 0:\n        diag['secs'] = time.time() - t0\n        return mid, [], [], [], diag\n    top1 = np.argpartition(-sc1, n1 - 1)[:n1] if n1 < n else np.where(ok)[0]\n    use_pop = ('ls' in _W) and _POP_LAM > 0\n    pop = (np.asarray(_W['ls'][a0:a0 + n], np.float32) + np.asarray(_W['lp'][a0:a0 + n], np.float32)) if use_pop else np.zeros(n, np.float32)\n    if use_pop and 'vf' in _W:\n        _vf = np.asarray(_W['vf'][a0:a0 + n]).astype(np.int64)\n        pop = pop + np.float32(_VW[0]) * ((_vf & 1) > 0) + np.float32(_VW[1]) * ((_vf & 2) > 0) + np.float32(_VW[2]) * ((_vf & 16) > 0) + np.float32(_VW[3]) * np.log1p(np.asarray(_W['nv'][a0:a0 + n], np.float32))\n    if use_pop and _POP_UNION > 0:\n        pp = np.where(ok, pop, -np.inf); ku = min(_POP_UNION, int(ok.sum()))\n        top1 = np.union1d(top1, np.argpartition(-pp, ku - 1)[:ku])\n    bits = _W['bits']\n    fz, idx = [], []\n    for i in top1:\n        fp = chem.raw_fingerprint(smis[i])\n        if fp is None:\n            continue\n        fz.append(float(fp[bits].astype(np.float32) @ z)); idx.append(int(i))\n    diag['n_pass2'] = len(idx)\n    if not idx:\n        diag['secs'] = time.time() - t0\n        return mid, [], [], [], diag\n    fz = np.asarray(fz, np.float64); idx = np.asarray(idx)\n    keyc = {}\n    def key(j):\n        if j not in keyc:\n            keyc[j] = chem.score_key(smis[idx[j]]); diag['n_keyed'] += 1\n        return keyc[j]\n    for j in np.argsort(-fz, kind='stable'):        # gate quantity = v16's pc_fz[0] (best non-pool structure by raw f.z)\n        k = key(j)\n        if k is not None and k not in _W['pool_keys']:\n            diag['fz_top'] = float(fz[j]); break\n    zf = (fz - fz.mean()) / (fz.std() + 1e-9)\n    sc = zf + _POP_LAM * pop[idx]\n    order = np.argsort(-sc, kind='stable')\n    out, out_s, out_k, seen = [], [], [], set()\n    for j in order:\n        k = key(j)\n        if k is None or k in seen:\n            continue\n        seen.add(k)\n        if k in _W['pool_keys']:\n            diag['n_in_pool'] += 1\n            continue\n        out.append(smis[idx[j]]); out_s.append(float(sc[j])); out_k.append(k); diag.setdefault('pop_list', []).append(float(pop[idx[j]]))\n        if len(out) >= K:\n            break\n    diag['n_listed'] = len(out)\n    diag['secs'] = time.time() - t0\n    return mid, out, out_s, out_k, diag\n"
# PubChem-only channel in its own process (S1 code snapshot + FPNet A+B of casmi26-v3-models) -- identical to v3.6
CORE = '"""P_pubchem probe core (lever 3). Embedded verbatim into the Kaggle notebook (written to /kaggle/working and imported,\nso worker processes can import it) and imported directly by the local smoke test.\n\nPer molecule:\n  1. f.z logits of the A+B FPNet ensemble, exactly like Engine.model_logits: z = 0.5 * (mean per-spectrum logits +\n     mean per-polarity merged-spectrum logits); models averaged inside ModelBank.\n  2. PubChem window: +-10 ppm around the target neutral mass (median over the molecule\'s spectra), no subsampling.\n  3. pass 1 (src/casmi/pubchem.py tier): partial f.z on the ECFP4 block of the selected bits, keep top PC_N1 = 1000.\n  4. pass 2: full selected-bit fingerprints, full f.z, sort descending.\n  5. walk down the f.z order, compute the metric score key (tautomer-canonical InChIKey14); keep a structure only if\n     its key is NOT in the candidate pool (train U COCONUT) and not already listed; stop at 25.\n  An empty list becomes the single \'CCO\' fallback (never padded).\nReading: sum of reciprocal ranks of PubChem-only truths / ~130 public molecules.\n"""\nfrom __future__ import annotations\n\nimport os\nimport time\n\nimport numpy as np\n\nPC_N1 = 5000\nPPM = 10.0\nK = 25\n\n_W = {}\n\n\n# ------------------------------------------------------------------------------------------ model part (main process)\ndef molecule_logits(bank, spectra):\n    """spectra: list of dict(mz, it, mode, adduct, prec, ce, ce_n). Returns z_avg (nbits,) float32 or None."""\n    from casmi import chem, fpnet\n    from casmi.spectra import merge_spectra\n    items_s = []\n    for s in spectra:\n        pm, pi = fpnet.prep_peaks(s[\'mz\'], s[\'it\'], s[\'prec\'])\n        ce_ok = s[\'ce\'] is not None and not np.isnan(s[\'ce\'])\n        items_s.append(dict(mz=pm, it=pi, prec=float(s[\'prec\']), adduct_ix=chem.adduct_index(s[\'adduct\']),\n                            ce=float(s[\'ce\']) if ce_ok else 0.0, ce_known=1.0 if ce_ok else 0.0,\n                            n_merged=min(int(s.get(\'ce_n\', 1)), 8), mode=float(s[\'mode\'])))\n    items_m = []\n    for md in (1, -1):\n        grp = [s for s in spectra if s[\'mode\'] == md]\n        if not grp:\n            continue\n        mm, ii = merge_spectra([(s[\'mz\'], s[\'it\']) for s in grp])\n        prec = float(np.median([s[\'prec\'] for s in grp]))\n        pm, pi = fpnet.prep_peaks(mm, ii, prec)\n        ces = [s[\'ce\'] for s in grp if s[\'ce\'] is not None and not np.isnan(s[\'ce\'])]\n        adducts = [s[\'adduct\'] for s in grp]\n        ad = max(adducts, key=adducts.count)          # deterministic tie-break (first occurrence)\n        items_m.append(dict(mz=pm, it=pi, prec=prec, adduct_ix=chem.adduct_index(ad),\n                            ce=float(np.mean(ces)) if ces else 0.0, ce_known=1.0 if ces else 0.0,\n                            n_merged=min(sum(max(1, int(s.get(\'ce_n\', 1))) for s in grp), 8), mode=float(md)))\n    if not items_s:\n        return None\n    zs, _ = bank.logits_el(items_s)\n    zm, _ = bank.logits_el(items_m)\n    return (0.5 * (zs.mean(0) + zm.mean(0))).astype(np.float32)\n\n\n# ------------------------------------------------------------------------------------------ PubChem part (workers)\ndef init_worker(pc_dir, bits_path, pool_meta_path, code_dir=None):\n    import sys\n    if code_dir and code_dir not in sys.path:\n        sys.path.insert(0, code_dir)\n    import pandas as pd\n    from casmi import chem\n    _W[\'chem\'] = chem\n    _W[\'mass\'] = np.load(os.path.join(pc_dir, \'pc_mass.npy\'), mmap_mode=\'r\')\n    _W[\'off\'] = np.load(os.path.join(pc_dir, \'pc_off.npy\'), mmap_mode=\'r\')\n    _W[\'buf\'] = np.load(os.path.join(pc_dir, \'pc_smiles.npy\'), mmap_mode=\'r\')\n    bits = np.load(bits_path)\n    _W[\'bits\'] = bits\n    _W[\'sel_e\'] = np.where(bits < 4096)[0]\n    _W[\'raw_e\'] = bits[_W[\'sel_e\']]\n    _W[\'pool_keys\'] = set(pd.read_parquet(pool_meta_path, columns=[\'key\']).key.values.tolist())\n    r = chem._rdkit()\n    _W[\'ecfp4\'] = r[\'gen\'].GetMorganGenerator(radius=2, fpSize=4096)\n    _W[\'Chem\'] = r[\'Chem\']\n\n\ndef _window(target):\n    tol = target * PPM * 1e-6\n    a = int(np.searchsorted(_W[\'mass\'], target - tol, \'left\')); b = int(np.searchsorted(_W[\'mass\'], target + tol, \'right\'))\n    off = np.asarray(_W[\'off\'][a:b + 1]).astype(np.int64)\n    if b <= a:\n        return []\n    raw = bytes(_W[\'buf\'][off[0]:off[-1]])\n    base = off[0]\n    return [raw[off[i] - base:off[i + 1] - base].decode(\'ascii\') for i in range(b - a)]\n\n\ndef probe_one(task):\n    """task = (molecule_id, target_mass, z (nbits,) float32). Returns (molecule_id, [smiles], [f.z], [score keys], diag dict)."""\n    mid, target, z = task\n    t0 = time.time()\n    chem = _W[\'chem\']; Chem = _W[\'Chem\']; gen = _W[\'ecfp4\']\n    smis = _window(float(target))\n    n = len(smis)\n    diag = dict(molecule_id=mid, n_window=n, n_pass1=0, n_pass2=0, n_keyed=0, n_in_pool=0, n_listed=0)\n    if n == 0:\n        diag[\'secs\'] = time.time() - t0\n        return mid, [], [], [], diag\n    raw_e = _W[\'raw_e\']; z_e = z[_W[\'sel_e\']].astype(np.float32)\n    E = np.zeros((n, len(raw_e)), np.float32); ok = np.zeros(n, bool)\n    for i, s in enumerate(smis):\n        m = Chem.MolFromSmiles(s)\n        if m is None:\n            continue\n        E[i] = gen.GetFingerprintAsNumPy(m)[raw_e]; ok[i] = True\n    sc1 = E @ z_e\n    sc1[~ok] = -np.inf\n    n1 = min(PC_N1, int(ok.sum()))\n    diag[\'n_pass1\'] = n1\n    if n1 == 0:\n        diag[\'secs\'] = time.time() - t0\n        return mid, [], [], [], diag\n    top1 = np.argpartition(-sc1, n1 - 1)[:n1] if n1 < n else np.where(ok)[0]\n    bits = _W[\'bits\']\n    fz, idx = [], []\n    for i in top1:\n        fp = chem.raw_fingerprint(smis[i])\n        if fp is None:\n            continue\n        fz.append(float(fp[bits].astype(np.float32) @ z)); idx.append(int(i))\n    diag[\'n_pass2\'] = len(idx)\n    order = np.argsort(-np.asarray(fz), kind=\'stable\')\n    out, out_fz, out_k, seen = [], [], [], set()\n    for o in order:\n        s = smis[idx[o]]\n        k = chem.score_key(s)\n        diag[\'n_keyed\'] += 1\n        if k is None or k in seen:\n            continue\n        seen.add(k)\n        if k in _W[\'pool_keys\']:\n            diag[\'n_in_pool\'] += 1\n            continue\n        out.append(s); out_fz.append(float(fz[o])); out_k.append(k)\n        if len(out) >= K:\n            break\n    diag[\'n_listed\'] = len(out)\n    diag[\'secs\'] = time.time() - t0\n    return mid, out, out_fz, out_k, diag\n'
RUNNER = '"""PubChem-only channel for the final submission (runs in its own process so its casmi package\n(S1 snapshot, FPNet A+B) never collides with the v1 engine\'s casmi package).\n\nPer molecule: z = A+B logits (probe_core2.molecule_logits, identical to the probe that scored 0.037);\nbest_pool_fz = max f.z over the pool window (+-10 ppm, fallback 30 ppm) with the same z (as P1 logits.py);\nPubChem-only list = probe_core2.probe_one (top 25 by f.z, keys not in the pool) with f.z values and score keys.\nWrites a json {molecule_id: {pc, pc_fz, pc_keys, best_pool_fz, target}}.\nusage: python pc_runner.py <v3_code_dir> <v3_models_dir> <pool_dir> <pubchem_dir> <test_parquet> <out_json> <n_workers> [max_mols]\n"""\nimport os, sys, json, time\nimport numpy as np, pandas as pd\n\nif __name__ == \'__main__\':\n    V3CODE, V3MOD, POOL_DIR, PC_DIR, TEST, OUT, NW = sys.argv[1:8]\n    MAXM = int(sys.argv[8]) if len(sys.argv) > 8 else 0\n    NW = int(NW)\n    sys.path.insert(0, V3CODE); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n    import torch, glob\n    import probe_core2 as pc\n    from casmi import fpnet, chem\n    T0 = time.time()\n    models = sorted(glob.glob(os.path.join(V3MOD, \'fpnet_*.pt\')))\n    assert len(models) == 2, models\n    dev = \'cuda\' if torch.cuda.is_available() else \'cpu\'\n    bank = fpnet.ModelBank(models, device=dev)\n    bits = np.load(os.path.join(POOL_DIR, \'fp_bits.npy\')); nbits = len(bits)\n    pmass = pd.read_parquet(os.path.join(POOL_DIR, \'pool_meta.parquet\'), columns=[\'mass\']).mass.values.astype(np.float64)\n    assert np.all(np.diff(pmass) >= 0), \'pool not mass-sorted\'\n    pfp = np.load(os.path.join(POOL_DIR, \'pool_fp.npy\'), mmap_mode=\'r\')\n    te = pd.read_parquet(TEST)\n    te[\'nm\'] = chem.neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.values)\n    tasks, extra = [], {}\n    groups = list(te.groupby(\'molecule_id\', sort=False))\n    if MAXM:\n        groups = groups[:MAXM]\n    for mid, sub in groups:\n        nms = sub.nm.values[np.isfinite(sub.nm.values)]\n        if not len(nms):\n            continue\n        target = float(np.median(nms))\n        spectra = []\n        for r in sub.itertuples():\n            ce = r.collision_energy_ev\n            ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)\n            spectra.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),\n                                mode=1 if r.ionization_mode == \'positive\' else -1, adduct=r.adduct,\n                                prec=float(r.precursor_mz), ce=float(ce_arr.mean()) if len(ce_arr) else np.nan,\n                                ce_n=int(len(ce_arr)) if len(ce_arr) else 1))\n        spectra = spectra[:16]\n        try:\n            z = pc.molecule_logits(bank, spectra)\n        except Exception as e:\n            print(\'ERROR logits\', mid, repr(e), flush=True); z = None\n        if z is None:\n            continue\n        tol = target * 10e-6\n        a = np.searchsorted(pmass, target - tol, \'left\'); b = np.searchsorted(pmass, target + tol, \'right\')\n        if b <= a:\n            tol = target * 30e-6\n            a = np.searchsorted(pmass, target - tol, \'left\'); b = np.searchsorted(pmass, target + tol, \'right\')\n        if b > a:\n            F = np.unpackbits(np.asarray(pfp[a:b]), axis=1)[:, :nbits].astype(np.float64)\n            best = float((F @ z.astype(np.float64)).max())\n        else:\n            best = float(\'nan\')\n        extra[mid] = dict(best_pool_fz=best, target=target)\n        tasks.append((mid, target, z))\n    del bank; torch.cuda.empty_cache()\n    print(f\'logits for {len(tasks)} molecules {time.time()-T0:.0f}s\', flush=True)\n    res = {}\n    import multiprocessing as mp\n    ctx = mp.get_context(\'fork\' if sys.platform != \'win32\' else \'spawn\')\n    with ctx.Pool(NW, initializer=pc.init_worker, initargs=(PC_DIR, os.path.join(POOL_DIR, \'fp_bits.npy\'),\n                                                            os.path.join(POOL_DIR, \'pool_meta.parquet\'), V3CODE)) as P:\n        for k, (mid, smis, fzs, keys, d) in enumerate(P.imap_unordered(pc.probe_one, tasks, chunksize=1)):\n            res[mid] = dict(pc=smis, pc_fz=fzs, pc_keys=keys, fz_top=d.get(\'fz_top\'), pc_pop=d.get(\'pop_list\', []), **extra[mid])\n            if (k + 1) % 25 == 0 or k + 1 == len(tasks):\n                print(f\'  pubchem {k+1}/{len(tasks)} {time.time()-T0:.0f}s\', flush=True)\n    json.dump(res, open(OUT, \'w\'))\n    print(\'pc_runner done\', len(res), f\'{time.time()-T0:.0f}s\', flush=True)\n'
if CFG['PC_BANK'] in ('AB+full1', 'AB+full1np'):   # v45: add full1 (or its NP fine-tune) to the PubChem FPNet bank
    _old = "    assert len(models) == 2, models\n"
    assert RUNNER.count(_old) == 1, 'PubChem runner anchor missing'
    _f1 = (find('fpnet_full1np.pt') if CFG['PC_BANK'] == 'AB+full1np' else
           glob.glob('/kaggle/input/**/casmi26-fpnet-full1/**/fpnet_full1.pt', recursive=True)[0])
    RUNNER = RUNNER.replace(_old, _old + "    models = models + [%r]\n    print('pubchem FP bank', models, flush=True)\n" % _f1)
assert CORE.count('\nK = 25\n') == 1, 'PubChem list depth anchor missing'   # v49: list depth K from the env (join)
CORE = CORE.replace('\nK = 25\n', "\nK = int(os.environ.get('CASMI_PC_K', 25))\n")
os.environ['CASMI_PC_K'] = str(max(25, int(CFG['PC_JOIN_N'])))
open('/kaggle/working/probe_core2.py', 'w').write(CORE + V17_PATCH)
open('/kaggle/working/pc_runner.py', 'w').write(RUNNER)
print('v17 patch appended to probe_core2:', 'def probe_one' in V17_PATCH)
PC = {}
try:
    rr = subprocess.run([sys.executable, '/kaggle/working/pc_runner.py', V3CODE, V3MOD, POOL_DIR, PC_DIR,
                         os.path.join(COMP, 'test.parquet'), '/kaggle/working/pc_lists.json', '4'],
                        capture_output=True, text=True, timeout=4 * 3600)
    print(rr.stdout[-3000:]); print(rr.stderr[-3000:])
    PC = json.load(open('/kaggle/working/pc_lists.json'))
except Exception as e:
    print('PUBCHEM CHANNEL FAILED -> base lists only:', repr(e))
print('pubchem lists', len(PC), f'{time.time()-T0:.0f}s')
for _p in (PC.values() if isinstance(PC, dict) else []):   # v47: promotion inputs of the ORIGINAL top (c15 re-orders the lists)
    _p['S'] = float(_p['pc_fz'][0]) if _p.get('pc_fz') else None   # S = z(f.z) + POP_LAM pop (v17 patch score)
    _p['top_pop'] = float(_p['pc_pop'][0]) if _p.get('pc_pop') else 0.0
PC_DEEP = {}                             # v49: the join reads the deep list; merge / promotion / simulators see the first 25
if CFG['PC_JOIN_N'] > 0 and isinstance(PC, dict):
    for _m, _p in PC.items():
        PC_DEEP[_m] = dict(pc=list(_p['pc']), pc_fz=list(_p['pc_fz']), pc_keys=list(_p['pc_keys']), best_pool_fz=_p.get('best_pool_fz'))
        for _k in ('pc', 'pc_fz', 'pc_keys', 'pc_pop'):
            if _k in _p:
                _p[_k] = _p[_k][:25]
print('v49 PubChem list depth', os.environ['CASMI_PC_K'], '| deep lists for the join', len(PC_DEEP))

# ===== part 7 of 22 =====
# v32 clean pool channel: pool window (train U COCONUT, +-10 ppm) ranked by z(f.z of FPNet A+B) + POOLCH_POP_LAM * popularity.
# Same models and prior as the PubChem-only channel, so it carries no leakage from the engine-1 feature resources.
POOLCH = {}
if CFG['POOLCH_BETA'] > 0 or CFG['FINAL_SOURCE'] == 'poolch':
    POOL_RUNNER = r'''
import os, sys, json, time
import numpy as np, pandas as pd
if __name__ == '__main__':
    V3CODE, V3MOD, POOL_DIR, POP_DIR, TEST, OUT, POP_LAM = sys.argv[1:8]
    POP_LAM = float(POP_LAM)
    sys.path.insert(0, V3CODE); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import torch, glob
    import probe_core2 as pc
    from casmi import fpnet, chem
    T0 = time.time()
    models = sorted(glob.glob(os.path.join(V3MOD, 'fpnet_*.pt')))
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    bank = fpnet.ModelBank(models, device=dev)
    nbits = len(np.load(os.path.join(POOL_DIR, 'fp_bits.npy')))
    meta = pd.read_parquet(os.path.join(POOL_DIR, 'pool_meta.parquet'), columns=['key', 'smiles', 'mass'])
    pmass = meta.mass.values.astype(np.float64); pkey = meta.key.values; psmi = meta.smiles.values
    pfp = np.load(os.path.join(POOL_DIR, 'pool_fp.npy'), mmap_mode='r')
    pop = np.load(os.path.join(POP_DIR, 'pool_lsid.npy')).astype(np.float64) + np.load(os.path.join(POP_DIR, 'pool_lpmid.npy')).astype(np.float64)
    te = pd.read_parquet(TEST)
    te['nm'] = chem.neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.values)
    res = {}
    for mid, sub in te.groupby('molecule_id', sort=False):
        nms = sub.nm.values[np.isfinite(sub.nm.values)]
        if not len(nms):
            continue
        target = float(np.median(nms))
        spectra = []
        for r in sub.itertuples():
            ce = r.collision_energy_ev
            ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
            spectra.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                                mode=1 if r.ionization_mode == 'positive' else -1, adduct=r.adduct,
                                prec=float(r.precursor_mz), ce=float(ce_arr.mean()) if len(ce_arr) else np.nan,
                                ce_n=int(len(ce_arr)) if len(ce_arr) else 1))
        try:
            z = pc.molecule_logits(bank, spectra[:16])
        except Exception as e:
            print('ERROR logits', mid, repr(e), flush=True); z = None
        if z is None:
            continue
        a = b = 0
        for ppm in (10.0, 30.0):
            tol = target * ppm * 1e-6
            a = np.searchsorted(pmass, target - tol, 'left'); b = np.searchsorted(pmass, target + tol, 'right')
            if b > a:
                break
        if b <= a:
            continue
        F = np.unpackbits(np.asarray(pfp[a:b]), axis=1)[:, :nbits].astype(np.float64)
        fz = F @ z.astype(np.float64)
        s = (fz - fz.mean()) / (fz.std() + 1e-9) + POP_LAM * pop[a:b]
        out_s, out_k, seen = [], [], set()
        for j in np.argsort(-s, kind='stable'):
            k = pkey[a + j]
            if k in seen:
                continue
            seen.add(k); out_s.append(psmi[a + j]); out_k.append(k)
            if len(out_s) >= 40:
                break
        res[str(mid)] = dict(smiles=out_s, keys=out_k)
    json.dump(res, open(OUT, 'w'))
    print('pool channel done', len(res), f'{time.time()-T0:.0f}s', flush=True)
'''
    open('/kaggle/working/pool_runner.py', 'w').write(POOL_RUNNER)
    try:
        rr = subprocess.run([sys.executable, '/kaggle/working/pool_runner.py', V3CODE, V3MOD, POOL_DIR,
                             os.environ['CASMI_POP_DIR'], os.path.join(COMP, 'test.parquet'),
                             '/kaggle/working/pool_lists.json', str(CFG['POOLCH_POP_LAM'])],
                            capture_output=True, text=True, timeout=3600)
        print(rr.stdout[-1500:]); print(rr.stderr[-1500:])
        POOLCH = json.load(open('/kaggle/working/pool_lists.json'))
    except Exception as e:
        print('POOL CHANNEL FAILED:', repr(e))
print('pool channel lists', len(POOLCH), f'{time.time()-T0:.0f}s')


# ===== part 8 of 22 =====
# v1 engine code (the 0.358 model's engine) + fe_v4; pool symlinks; spectrum cache from train.parquet
sys.path.insert(0, V4CODE)
os.makedirs('work', exist_ok=True)
for f in ['pool_meta.parquet', 'pool_fp.npy', 'pool_frag_off.npy', 'pool_frag_mass.npy', 'fp_bits.npy', 'train_structs.parquet', 'train_fp_sel.npy']:
    src = os.path.join(POOL_DIR, f)
    dst = f'work/{f}'
    if not os.path.exists(dst):
        os.symlink(src, dst)
from casmi.build import build_spec_cache
build_spec_cache(os.path.join(COMP, 'train.parquet'), 'work')
import casmi; print('casmi from', casmi.__file__)
sys.path.insert(1, os.path.join(V4CODE, 'fe_v4'))
print(f'cache built {time.time()-T0:.0f}s')

# ===== part 9 of 22 =====
# v1 engine exactly as in v3.6 (FPNet A, EngineCfg(generate=True)) wrapped by V1FE (recording hooks + families)
import numpy as np, pandas as pd, torch, lightgbm as lgb
from casmi.library import Library
from casmi.pool import Pool
from casmi.engine import Engine, EngineCfg, FEATURES
from casmi import fpnet, chem
import v1engine
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
L = Library('work'); P = Pool('work')
tfp = np.load('work/train_fp_sel.npy')
_FULL = glob.glob('/kaggle/input/**/casmi26-fpnet-full1/**/fpnet_full1.pt', recursive=True)   # v4m
_BANK = [_FULL[0] if _FULL else os.path.join(V4MOD, 'fpnet_0.pt')]
if CFG['ENG1_BANK'] == 'full1np':                        # v45: NP fine-tuned full1 (kernel output casmi26-ft-full1np)
    _BANK = [find('fpnet_full1np.pt')]
elif CFG['ENG1_BANK'] == 'full1np+full1':
    _BANK = [find('fpnet_full1np.pt'), _FULL[0]]
if CFG['ENG1_BANK'] in ('full1+A', 'full1+A+B'):        # v45: average more FPNet checkpoints in the engine bank
    _BANK.append(os.path.join(V4MOD, 'fpnet_0.pt'))
if CFG['ENG1_BANK'] == 'full1+A+B':
    _BANK.append(os.path.join(V3MOD, 'fpnet_1.pt'))
bank = fpnet.ModelBank(_BANK, device=dev)
print('engine FP bank:', _BANK if _FULL else 'fpnet_0 (A) FALLBACK', flush=True)
E = Engine(L, P, tfp, EngineCfg(generate=True), bank)
V = v1engine.V1FE(E, [os.path.join(V4MOD, m['file']) for m in MAN['fe_models']], MAN['families'], device=dev)
if 'derivation' in MAN['families']:
    n_bad = V.mods['derivation'].self_test()
    print('derivation prior self-test mismatches:', n_bad)
    assert n_bad == 0, 'RDKit build differs from the one the derivation priors were built with'
RK = pickle.load(open(os.path.join(V4MOD, MAN['ranker']['file']), 'rb'))
RK_FEATS = list(RK['features']); RK_B = [lgb.Booster(model_str=s) for s in RK['boosters']]
def rank_score(X, names):
    pos = {n: i for i, n in enumerate(names)}
    miss = [f for f in RK_FEATS if f not in pos]
    assert not miss, f'ranker features not produced (would be zero-filled): {miss}'
    Xs = np.ascontiguousarray(X[:, [pos[f] for f in RK_FEATS]], dtype=np.float32)
    return np.mean([b.predict(Xs, num_threads=4) for b in RK_B], axis=0)
print('engine ready; ranker features', len(RK_FEATS), 'boosters', len(RK_B), f'{time.time()-T0:.0f}s')

# ===== part 10 of 22 =====
# v49: PubChem join (public huseyinemreaksoy "v4n Fusion + PubChem join", LB 0.409 -> 0.420). The best PC_JOIN_N
# PubChem-only proposals enter the v1 engine as ordinary candidates (all features, placed by the ranker) for molecules
# whose library_max < PC_JOIN_MAX_LIB. pc_join.py below is that notebook's module, verbatim. PC_JOIN_N = 0: off.
import types
PCJ_SRC = r'''"""PubChem join: hand the best N PubChem-only candidates to the v1 engine as extra candidates (flag PC_JOIN_N; off = 0).

Today the PubChem channel (nb/04) lists 25 structures outside the main pool by FPNet f.z and stage B of fusion_core
puts them into fixed slots (4, 8, 12, ...). Here the first N of that list enter the v1 engine's candidate set, get every
feature a candidate gets (analog propagation, f.z views, fragmentation, subformula, the fe_v4 families) and are placed
by the ranker. Nothing inside the public `casmi` package is edited: `install` wraps two methods of the engine object.

How a candidate enters. `Engine.candidates(target, drop_pid, generated)` appends a list of dicts (smiles, key, formula,
mass, n_heavy, fp, frags, sim, steps, tan) behind the pool rows; that is how the derivative generator's products enter
(pool id -1). An injected PubChem candidate is one more such dict (`candidate_record`), with two differences:
  * it is NOT flagged as generated: is_gen, gen_parent_sim, gen_steps, gen_parent_tan are 0, n_gen and gen_rank_fz count
    real generator products only, and the families see is_gen = 0 (derivation: the dp_* "pool candidate" columns). It
    has no library spectrum (train_sid -1: lib_* = 0), no pool id (per-structure records of frag2 / fragnet /
    analog_struct are computed from the SMILES, as for generated candidates);
  * order = 'first' (default): the generator treats the injected keys as pool keys, so a derivative of an analog that
    equals a PubChem candidate is logged as a derivable pool row (dp_hit and the other dp_* features) instead of
    becoming a generated twin. order = 'after': the generator runs as today and an injected candidate whose key was
    generated is dropped (the generated copy stays).
Injected rows sit last in the candidate order, so under the public ranker's stable-tie ranks (reviews/ranker-2026-10-02.md
section 2) they carry the worst order code; RANKER 'public_free' / 'blend' remove that.

    install(E, V)                                       # once, after v1engine.V1FE(E, ...)
    if library_max(E, spectra, target) < MAX_LIB: ...   # optional gate: no injection for molecules with library evidence
    recs = build_records(smiles[:N], keys[:N], chem, fragmod, E.pool.bits)
    set_injection(E, recs)                              # before V.run(spectra, target); set_injection(E, []) = today
    C, X, F, names, info = V.run(spectra, target)
    inj = injected_mask(E, C)                           # which rows of C came from PubChem
    score = choose_score(CFG['RANKER'], OUR_RK, C.formula, X, F, FEATURES, names, lib_max, rank_score, CFG['RANKER_LIB_GATE'], inj)

Ranking. `choose_score` is ranker_infer.choose_score with one change: where that function recomputes the seven rank
features order-free (modes 'public_free', 'ours', 'blend'), ties are averaged inside a tier and pool / generated rows come
before injected rows of the same value (`order_free_join`). Without it an injected decoy tops the list of a quarter of
the molecules whose answer is a pool row (reviews/pcjoin-2026-10-02.md section 3); with it the public ranker's accidental
"pool rows first" order code is kept for the join and dropped inside the pool. With no injected row it equals
ranker_infer.choose_score exactly.

Pure helpers (no engine, covered by test_pc_join.py): select_injection (N and the gates), split_for_slots (the PubChem
dict that is left for the slot merge), inject_last, rank_two_tier, order_free_join, choose_score.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

DEFAULTS = dict(PC_JOIN_N=0,            # how many PubChem candidates enter the v1 engine; 0 = off (today's notebook)
                PC_JOIN_ORDER='first',  # 'first' | 'after' (see the module docstring)
                PC_JOIN_MAX_LIB=None,   # inject only when the molecule's best library similarity (library_max, the engine's
                                        #   lib_max) is below this; 0.7 keeps class-1-like lists as today; None = no gate
                PC_JOIN_MIN_REL=None,   # inject only candidates with f.z - best pool f.z above this (None = no gate)
                PC_JOIN_SLOTS='all')    # slot merge afterwards: 'all' = the first 25 of the list as today, fusion_core
                                        #   unchanged (proposals the ranker placed in the top 25 are skipped by merge()),
                                        #   'rest' = only proposals that were not injected, 'none'; the three differ by
                                        #   less than 0.006 MRR on every molecule type (review section 3)


# ------------------------------------------------------------------------------------------------ pure helpers
def select_injection(pc: Optional[dict], n: int, lib_max: Optional[float] = None, max_lib: Optional[float] = None,
                     min_rel: Optional[float] = None, absent: Optional[bool] = None) -> List[int]:
    """Indices into pc['pc'] to inject: the first n of the f.z order, gated.
    max_lib: nothing when lib_max >= max_lib. min_rel: only candidates with pc_fz - best_pool_fz > min_rel (when the pool
    window is empty every candidate passes). absent: an external "truth probably absent" flag; False injects nothing."""
    if not pc or not pc.get('pc') or n <= 0:
        return []
    if max_lib is not None and lib_max is not None and lib_max >= max_lib:
        return []
    if absent is False:
        return []
    idx = list(range(min(n, len(pc['pc']))))
    if min_rel is not None:
        bp = pc.get('best_pool_fz')
        if bp is not None and np.isfinite(bp):
            idx = [i for i in idx if pc['pc_fz'][i] - bp > min_rel]
    return idx


def split_for_slots(pc: Optional[dict], injected: Sequence[int], mode: str = 'all', k: int = 25) -> Optional[dict]:
    """The PubChem dict stage B of fusion_core should see after an injection. 'all': unchanged (first k). 'rest': the
    injected entries are removed and the next ones move up. 'none': None. The gate quantity keeps the ORIGINAL top
    f.z (`fz_top`), so the early-slot decision does not move."""
    if not pc or not pc.get('pc') or mode == 'none':
        return None
    drop = set(injected) if mode == 'rest' else set()
    keep = [i for i in range(len(pc['pc'])) if i not in drop][:k]
    if not keep:
        return None
    out = {kk: v for kk, v in pc.items() if kk not in ('pc', 'pc_fz', 'pc_keys', 'pc_form')}
    out['pc'] = [pc['pc'][i] for i in keep]; out['pc_fz'] = [pc['pc_fz'][i] for i in keep]; out['pc_keys'] = [pc['pc_keys'][i] for i in keep]
    if out.get('fz_top') is None:
        out['fz_top'] = pc['pc_fz'][0]
    return out


def inject_last(generated: Optional[list], records: Sequence[dict], pool_keys: set) -> List[dict]:
    """Generated products + the injected records whose key is neither a pool key of the window, nor generated, nor repeated."""
    g = list(generated or [])
    seen = set(pool_keys) | {x['key'] for x in g}
    for r in records:
        if r['key'] in seen:
            continue
        seen.add(r['key']); g.append(r)
    return g


# ------------------------------------------------------------------------------------------------ ranking
# rank feature -> (source feature, sign so that larger = better, absolute value first); == ranker_infer.RANK_SOURCES
RANK_SOURCES = {'lib_max_rank': ('lib_max', 1, False), 'ap_rank': ('ap', 1, False), 'fz_rank': ('fz', 1, False), 'el_rank': ('el_sum', -1, False),
                'fr_rank': ('fr_int', 1, False), 'sf_rank': ('sf_int', 1, False), 'mass_ppm_rank': ('mass_ppm', -1, True)}


def rank_two_tier(x: np.ndarray, tier: np.ndarray) -> np.ndarray:
    """0 = best (largest x) .. 1 = worst. Ties share the average rank inside a tier; among equal values tier 0 comes
    before tier 1. With a single tier this is the average-tie rank of ranker_infer._rank_avg."""
    n = len(x)
    if n == 0:
        return np.zeros(0)
    x = np.asarray(x, np.float64); tier = np.asarray(tier, np.int64)
    o = np.lexsort((tier, -x)); xs = x[o]; ts = tier[o]
    b = np.r_[True, (xs[1:] != xs[:-1]) | (ts[1:] != ts[:-1])]; bid = np.cumsum(b) - 1
    st = np.flatnonzero(b); en = np.r_[st[1:], n]
    r = np.empty(n); r[o] = ((st + en - 1) / 2.0)[bid]
    return r / max(1, n - 1)


def order_free_join(X: np.ndarray, names: Sequence[str], inj: Optional[np.ndarray] = None) -> np.ndarray:
    """Copy of one molecule's engine features with the seven rank features recomputed from their float32 sources:
    order-free among pool and generated rows, injected rows (inj True) last among ties."""
    names = list(names); X2 = np.array(X, np.float32, copy=True)
    tier = np.zeros(len(X2), np.int64) if inj is None else np.asarray(inj).astype(np.int64)
    for f, (src, sgn, ab) in RANK_SOURCES.items():
        if f in names and src in names:
            v = X2[:, names.index(src)].astype(np.float64)
            X2[:, names.index(f)] = rank_two_tier(sgn * (np.abs(v) if ab else v), tier)
    return X2


def _z(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, np.float64)
    if len(v) < 2:
        return np.zeros(len(v))
    s = v.std(ddof=1)
    return (v - v.mean()) / s if s > 1e-9 else np.zeros(len(v))


def choose_score(mode: str, ranker, formulas, X, F, names_x, names_f, lib_max: float, public_score: Callable, lib_gate: Optional[float] = None,
                 inj: Optional[np.ndarray] = None, bias: float = 0.0) -> np.ndarray:
    """Base-list score of one molecule whose candidate set may hold injected rows (drop-in for ranker_infer.choose_score).
    mode 'public': the public ranker as it is (injected rows are last in candidate order, so its stable-tie ranks already
    put them behind pool rows of the same value). 'public_free' / 'ours' / 'blend': as in ranker_infer, on the features
    of order_free_join. lib_gate: lib_max >= gate keeps the public ranker as it is. bias: injected rows lose
    bias x (standard deviation of the list's scores); 0 = off (a stronger pool prior, not needed locally)."""
    names_x = list(names_x); names_f = list(names_f); names = names_x + names_f
    if mode == 'public' or (lib_gate is not None and lib_max >= lib_gate):
        s = np.asarray(public_score(np.concatenate([X, F], 1), names), np.float64)
    else:
        Xo = order_free_join(X, names_x, inj)
        pub = lambda: np.asarray(public_score(np.concatenate([Xo, F], 1), names), np.float64)
        if mode == 'public_free':
            s = pub()
        elif mode in ('ours', 'blend'):
            import ranker_infer as RI
            E = RI.confidence_features(Xo, names_x, formulas)
            px = {n: i for i, n in enumerate(names_x)}; pf = {n: i for i, n in enumerate(names_f)}
            M = np.ascontiguousarray(np.stack([Xo[:, px[f[3:]]] if f.startswith('x__') else (E[f[3:]] if f.startswith('e__') else np.asarray(F[:, pf[f]], np.float32))
                                               for f in ranker.features], 1), dtype=np.float32)
            ours = np.mean([b.predict(M, num_threads=4) for b in ranker.boosters], axis=0)
            s = np.asarray(ours, np.float64) if mode == 'ours' else _z(ours) + _z(pub())
        else:
            raise ValueError(mode)
    if bias and inj is not None and np.any(inj) and len(s) > 1:
        s = s - bias * float(np.std(s, ddof=1)) * np.asarray(inj, np.float64)
    return s


# ------------------------------------------------------------------------------------------------ engine side
def candidate_record(smiles: str, key: Optional[str], chem, fragmod, bits: np.ndarray, rank: int = -1, fz: float = float('nan'),
                     standardize: bool = True) -> Optional[dict]:
    """Everything Engine.candidates needs for one extra structure, computed like Engine.generate does for a product:
    standardised SMILES, formula / exact mass / heavy atoms, selected fingerprint bits (float32 0/1), depth-2 fragment
    masses. `key` = the metric key the PubChem channel already computed (None: computed here, about 8 ms)."""
    std = chem.standardize_smiles(smiles) if standardize else smiles
    if std is None:
        std = smiles                                   # stays charged: keep the PubChem form
    p = chem.mol_props(std)
    if p is None:
        return None
    fp = chem.raw_fingerprint(std)
    if fp is None:
        return None
    if key is None:
        key = chem.score_key(std)
        if key is None:
            return None
    return dict(smiles=std, key=key, formula=p[0], mass=p[1], n_heavy=p[2], fp=fp[bits].astype(np.float32),
                frags=fragmod.fragments_for_smiles(std), sim=0.0, steps=0, tan=0.0, parent=-1, raw=None, combo=None,
                pc_smiles=smiles, pc_rank=int(rank), pc_fz=float(fz))


def build_records(smiles: Sequence[str], keys: Sequence[Optional[str]], chem, fragmod, bits: np.ndarray, fz: Optional[Sequence[float]] = None,
                  cache: Optional[Dict[str, dict]] = None) -> List[dict]:
    out = []
    for i, (s, k) in enumerate(zip(smiles, keys)):
        r = cache.get(s) if cache is not None else None
        if r is None:
            r = candidate_record(s, k, chem, fragmod, bits)
            if cache is not None and r is not None:
                cache[s] = r
        if r is not None:
            r = dict(r, pc_rank=i, pc_fz=float(fz[i]) if fz is not None else float('nan'))
            out.append(r)
    return out


def library_max(E, spectra: Sequence[dict], target: float, exclude=None, drop_pid: int = -1) -> float:
    """The engine's `lib_max` of a molecule (best library similarity of any candidate) without running the engine:
    the L stage of Engine.run only (library window, entropy search per query spectrum, candidates of the pool window).
    Injected rows have no library spectrum, so the value is the same with and without an injection; it lets the
    PC_JOIN_MAX_LIB gate decide before the one engine pass. Checked against info['lib_max'] in scratch/pcjoin/check_dropin.py."""
    from casmi import spectra as spmod
    cfg, L, P = E.cfg, E.L, E.pool
    cand = P.window(target, cfg.ppm_win)
    if len(cand) == 0:
        cand = P.window(target, cfg.ppm_fallback)
    if drop_pid >= 0:
        cand = cand[cand != drop_pid]
    sids = set(int(x) for x in P.train_sid[cand] if x >= 0)
    best = 0.0
    if not sids:
        return best
    for q in list(spectra)[:cfg.max_query_spectra]:
        qm, qp = L.prep(q['mz'], q['it'], cfg.search)
        if len(qm) == 0:
            continue
        lc = L.window(target, cfg.search.ppm_win, exclude, q['mode'])
        if len(lc) == 0:
            continue
        sc = spmod.search(qm, qp, lc, L.off, L.mz, L.it, cfg.search.tol, cfg.search.ppm_tol, cfg.search.floor, cfg.search.topk, cfg.search.power,
                          cfg.search.ent_weight, 0)
        for j, x in enumerate(lc):
            if sc[j] > best and int(L.sid[x]) in sids:
                best = float(sc[j])
    return best


def install(E, V=None, order: str = 'first'):
    """Wrap E.generate / E.candidates (and V.view) so that the records of `set_injection` join the candidate set.
    Call after hooks_v1.install (i.e. after V1FE was built). With no injection set the engine behaves exactly as before."""
    assert order in ('first', 'after')
    if getattr(E, '_pc_installed', False):
        E._pc_order = order
        return
    E._pc_installed = True; E._pc_order = order; E._pc_inject = []; E._pc_last = []
    gen0, cand0 = E.generate, E.candidates

    def generate(analogs, target, exclude_keys):
        if E._pc_inject and E._pc_order == 'first':
            exclude_keys = set(exclude_keys) | {r['key'] for r in E._pc_inject}
        return gen0(analogs, target, exclude_keys)

    def candidates(target, drop_pid=-1, generated=None):
        E._pc_last = []
        if not E._pc_inject:
            return cand0(target, drop_pid, generated)
        P = E.pool
        win = P.window(target, E.cfg.ppm_win)
        if len(win) == 0:
            win = P.window(target, E.cfg.ppm_fallback)
        if drop_pid >= 0:
            win = win[win != drop_pid]
        n_gen = len(generated or [])
        g = inject_last(generated, E._pc_inject, set(P.key[c] for c in win))
        C = cand0(target, drop_pid, g)
        n_inj = len(g) - n_gen
        if n_inj:
            C.is_gen[len(C.pid) - n_inj:] = 0.0          # not a generator product: gen_* stay 0, n_gen counts real products
            E._pc_last = g[n_gen:]
        return C

    E.generate = generate; E.candidates = candidates
    if V is not None:
        view0 = V.view

        def view(rec, prep, target, C, X, features_v1):
            v = view0(rec, prep, target, C, X, features_v1)
            if E._pc_last:
                v.is_gen = np.asarray(C.is_gen, np.float32).copy()      # families: injected rows are pool-like, not generated
            return v
        V.view = view


def set_injection(E, records: Optional[Sequence[dict]]):
    E._pc_inject = list(records or [])


def injected_mask(E, C) -> np.ndarray:
    """Boolean mask over the candidates of the last run: True for injected PubChem rows (they are the last rows)."""
    m = np.zeros(len(C.pid), bool)
    n = len(getattr(E, '_pc_last', []) or [])
    if n:
        m[len(m) - n:] = True
    return m


def injected_info(E) -> List[dict]:
    """The records that actually entered the last run (after de-duplication), in candidate order."""
    return list(getattr(E, '_pc_last', []) or [])
'''
pc_join = types.ModuleType('pc_join'); pc_join.__file__ = '<pc_join>'
exec(compile(PCJ_SRC, 'pc_join.py', 'exec'), pc_join.__dict__); sys.modules['pc_join'] = pc_join
if CFG['PC_JOIN_N'] > 0:
    from casmi import frag as fragmod
    pc_join.install(E, V, CFG['PC_JOIN_ORDER'])
print('v49 PubChem join: N', CFG['PC_JOIN_N'], '| order', CFG['PC_JOIN_ORDER'], '| max lib', CFG['PC_JOIN_MAX_LIB'])


# ===== part 11 of 22 =====
# all molecules -> base lists (v3.6 spectra construction and ordering)
te = pd.read_parquet(os.path.join(COMP, 'test.parquet'))
te['nm'] = chem.neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.values)
mols = list(te.groupby('molecule_id', sort=False))
BASE, n_err = {}, 0
n_join, n_join_mol, n_join_err, n_lm_diff = 0, 0, 0, 0   # v49 PubChem join counters
LIBSIM = {}
_LIBCOL = list(FEATURES).index('lib_max')
GEN_KEYS = {}
POOLPOP_MU = CFG['POOLPOP_MU']
POOL_POP = np.load(find('pool_lsid.npy')).astype(np.float64) + np.load(find('pool_lpmid.npy')).astype(np.float64)
assert len(POOL_POP) == len(P.key), (len(POOL_POP), len(P.key))
if any(VEND_W):
    POOL_POP = POOL_POP + vend_bonus(np.load(find('pool_vflags.npy')), np.load(find('pool_nvend.npy')))
    print('v34 vendor bonus on pool popularity, weights', VEND_W)
if CFG['NP_W_LOTUS'] or CFG['NP_W_NPATLAS']:
    _POOL_NP = np.load(find('pool_np.npy')).astype(np.int64)
    assert len(_POOL_NP) == len(POOL_POP)
    POOL_POP = POOL_POP + CFG['NP_W_LOTUS'] * ((_POOL_NP & 2) > 0) + CFG['NP_W_NPATLAS'] * ((_POOL_NP & 4) > 0)
n_pp = 0
print('v19 pool popularity re-rank, mu', POOLPOP_MU, 'pool', len(POOL_POP))
# v48 (public Apex v180): adduct reconciliation. When a molecule's spectra disagree on the neutral mass (> 15 ppm from
# the median), try the other adducts of the same polarity for the outlier and keep the one within 10 ppm of the median.
_R48 = dict(C=12.0, H=1.00782503207, N=14.0030740048, O=15.9949146196, Na=22.9897692809, K=38.96370668,
            Cl=34.96885268, Br=78.9183371)
_E48 = 0.00054857990; _PROT48 = _R48['H'] - _E48; _H2O48 = 2 * _R48['H'] + _R48['O']; _NH4_48 = _R48['N'] + 4 * _R48['H']
_FOR48 = _R48['C'] + 2 * _R48['H'] + 2 * _R48['O']; _ACE48 = 2 * _R48['C'] + 4 * _R48['H'] + 2 * _R48['O']
_ADD48 = {
    "[M+H]+": (1, 1, _PROT48), "[M+NH4]+": (1, 1, _NH4_48 - _E48), "[M+Na]+": (1, 1, _R48['Na'] - _E48),
    "[M+K]+": (1, 1, _R48['K'] - _E48), "[M-H2O+H]+": (1, 1, _PROT48 - _H2O48), "[M]+": (1, 1, -_E48),
    "[M-H]-": (1, 1, -_PROT48), "[M-H2O-H]-": (1, 1, -_PROT48 - _H2O48),
    "[M+CH2O2-H]-": (1, 1, _FOR48 - _PROT48), "[M+C2H4O2-H]-": (1, 1, _ACE48 - _PROT48),
    "[M+Cl]-": (1, 1, _R48['Cl'] + _E48), "[M+Br]-": (1, 1, _R48['Br'] + _E48), "[M]-": (1, 1, _E48),
    "[2M+H]+": (2, 1, _PROT48), "[2M+Na]+": (2, 1, _R48['Na'] - _E48), "[2M-H]-": (2, 1, -_PROT48),
    "[2M+CH2O2-H]-": (2, 1, _FOR48 - _PROT48),
}
_POS48 = ("[M+H]+", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M-H2O+H]+", "[M]+", "[2M+H]+", "[2M+Na]+")
_NEG48 = ("[M-H]-", "[M+Cl]-", "[M+CH2O2-H]-", "[M+C2H4O2-H]-", "[M-H2O-H]-", "[M]-", "[2M-H]-", "[M+Br]-")
def _neutral48(mz, adduct):
    spec = _ADD48.get(str(adduct))
    if spec is None:
        return float('nan')
    n, z, d = spec
    return (float(mz) * z - d) / n
def reconcile_target(mzs, adducts, declared):
    """Median neutral mass after snapping outlier spectra to a better-fitting adduct (None: no finite mass)."""
    mzs = np.asarray(mzs, np.float64); adducts = [str(a) for a in adducts]; declared = np.asarray(declared, np.float64)
    ok = np.isfinite(declared) & np.isfinite(mzs) & (mzs > 0)
    if int(ok.sum()) == 0:
        return None
    med = float(np.median(declared[ok]))
    if np.all(np.abs(declared[ok] - med) <= abs(med) * 15.0 / 1e6):
        return med
    fixed = declared.copy()
    for i in np.where(ok & (np.abs(declared - med) > abs(med) * 15.0 / 1e6))[0]:
        conf = _POS48 if '+' in adducts[i] else _NEG48
        best, bestd = float(declared[i]), abs(float(declared[i]) - med)
        for a in conf:
            nm = _neutral48(mzs[i], a)
            if nm == nm and abs(nm - med) < bestd:
                best, bestd = nm, abs(nm - med)
        if bestd <= abs(med) * 10.0 / 1e6:
            fixed[i] = best
    return float(np.median(fixed[ok]))
n_recon = 0
print('v48 adduct reconciliation', CFG['ADDUCT_RECON'])
for gi, (mid, sub) in enumerate(mols):
    nms = sub.nm.values[np.isfinite(sub.nm.values)]
    smis, keys, lib_max, scs, forms = [], [], 0.0, [], []
    pids_ = []
    if len(nms):
        target = float(np.median(nms))
        if CFG['ADDUCT_RECON']:
            try:
                _rt = reconcile_target(sub.precursor_mz.values, sub.adduct.values, sub.nm.values)
                if _rt is not None and abs(_rt - target) > 1e-4:
                    target = _rt; n_recon += 1
            except Exception as _e:
                print('adduct reconciliation failed', mid, repr(_e))
        spectra = []
        for r in sub.itertuples():
            ce = r.collision_energy_ev
            ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
            spectra.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                                mode=1 if r.ionization_mode == 'positive' else -1, adduct=r.adduct,
                                prec=float(r.precursor_mz), ce=float(ce_arr.mean()) if len(ce_arr) else np.nan,
                                ce_n=int(len(ce_arr)) if len(ce_arr) else 1))
        try:
            recs, _out, _lmj = [], {}, None
            if CFG['PC_JOIN_N'] > 0:      # v49 PubChem join (public huseyinemreaksoy notebook, same logic)
                try:
                    _p = PC_DEEP.get(mid) or PC_DEEP.get(str(mid))
                    # commit runs join every molecule (the smoke molecules are library hits): a bug must fail the commit
                    _gate = CFG['PC_JOIN_MAX_LIB'] if IS_RERUN else None
                    _lmj = pc_join.library_max(E, spectra, target) if _p else None   # commit runs check it too
                    if _p and (_gate is None or _lmj < _gate):
                        _ix = pc_join.select_injection(_p, int(CFG['PC_JOIN_N']))
                        recs = pc_join.build_records([_p['pc'][i] for i in _ix], [_p['pc_keys'][i] for i in _ix], chem, fragmod,
                                                     P.bits, fz=[_p['pc_fz'][i] for i in _ix])
                        recs = [r for r in recs if abs(r['mass'] - target) <= target * 30e-6]
                except Exception as e:
                    if not IS_RERUN:
                        raise
                    print('PC JOIN FAILED -> no injection', mid, repr(e)); recs = []; n_join_err += 1
                pc_join.set_injection(E, recs)
            try:
                C, X, F, names, info = V.run(spectra, target)
            except Exception as e:
                if not recs or not IS_RERUN:
                    raise
                print('JOINED RUN FAILED -> run without injection', mid, repr(e)); n_join_err += 1
                pc_join.set_injection(E, []); C, X, F, names, info = V.run(spectra, target)
            if CFG['PC_JOIN_N'] > 0:
                _ji = pc_join.injected_info(E)
                n_join += len(_ji); n_join_mol += int(len(_ji) > 0)
                _out = {len(C.pid) - len(_ji) + t: d['pc_smiles'] for t, d in enumerate(_ji)}   # injected rows keep the PubChem SMILES
                if (gi + 1) % 50 == 0:            # per-SMILES caches of pid < 0 rows grow with the injected rows
                    for _fm, _c in (('fragnet', '_GEN'), ('frag2', '_GF'), ('frag2', '_GC')):
                        if _fm in V.mods and hasattr(V.mods[_fm], _c):
                            getattr(V.mods[_fm], _c).clear()
            lib_max = float(info.get('lib_max', 0.0))
            if CFG['PC_JOIN_N'] > 0 and _lmj is not None:
                n_lm_diff += int(abs(float(_lmj) - lib_max) > 1e-6)   # pc_join.library_max must equal the engine's lib_max
            LIBSIM[mid] = {C.key[i]: float(X[i, _LIBCOL]) for i in range(len(C.pid)) if C.train_sid[i] >= 0}
            if len(C.pid):
                score = rank_score(np.concatenate([X, F], 1), list(FEATURES) + list(names))
                order = np.argsort(-score, kind='stable')
                seen = set()
                for i in order:
                    k = C.key[i]
                    if k in seen: continue
                    seen.add(k); smis.append(_out.get(int(i), C.smiles[i])); keys.append(k); scs.append(float(score[i])); forms.append(C.formula[i]); pids_.append(int(C.pid[i]))
                    if len(smis) >= TOPN: break
        except Exception as e:
            print('ERROR', mid, repr(e)); n_err += 1
    GEN_KEYS[mid] = {k for k, p in zip(keys, pids_) if p < 0} if len(pids_) == len(keys) else set()   # before re-order
    if POOLPOP_MU > 0 and len(scs) > 1:            # v19: popularity re-rank of the top-60 base list
        try:
            s_ = np.asarray(scs, np.float64); z_ = (s_ - s_.mean()) / (s_.std() + 1e-9)
            pid_ = np.asarray(pids_); isg_ = pid_ < 0
            f_ = z_ + POOLPOP_MU * np.where(isg_, 0.0, POOL_POP[np.maximum(pid_, 0)])
            pool_i = np.where(~isg_)[0]; o_ = np.empty(len(pid_), np.int64)
            o_[isg_] = np.where(isg_)[0]; o_[~isg_] = pool_i[np.argsort(-f_[pool_i], kind='stable')]   # generated keep their slots
            smis = [smis[i] for i in o_]; keys = [keys[i] for i in o_]; scs = [float(f_[i]) for i in o_]
            forms = [forms[i] + ('|gen' if isg_[i] else '') for i in o_]      # generated form their own ICEBERG groups
            n_pp += 1
        except Exception as e:
            print('poolpop failed', mid, repr(e))
    BASE[mid] = (smis, keys, lib_max, scs, forms)
    if (gi + 1) % 25 == 0 or gi == len(mols) - 1:
        print(f'  {gi+1}/{len(mols)} molecules {time.time()-T0:.0f}s', flush=True)
print('errors', n_err, '| popularity re-ranked lists', n_pp, '| v48 adduct-reconciled targets', n_recon)
print('v49 PubChem join: injected rows', n_join, 'in', n_join_mol, 'molecules, failures', n_join_err,
      '| library_max != engine lib_max:', n_lm_diff)
assert IS_RERUN or CFG['PC_JOIN_N'] == 0 or n_err == 0, 'base-list errors with the PubChem join on: fix before submitting'

# ===== part 12 of 22 =====
# v45: same-formula isomer re-scoring with GLOBAL scales (CFG['FUSE_MODE'] == 'global').
# The public fusion z-scores the ranker score and every forward-model score inside each formula group. In a 2-member
# group every z is +-0.71 whatever the real gap, so a near-tie in ICEBERG can overturn a clear ranker lead. Here each
# column is centred inside the group but divided by ONE scale per column: the median within-group std of that column
# over all groups of the same step (all molecules). Big gaps stay big, tiny gaps stay tiny. Missing values -> 0.
import math as _m


def _gl_get(smis, keys, sc):
    if isinstance(sc, dict):
        def of(i):
            v = sc.get(smis[i])
            if v is None and keys is not None:
                v = sc.get(keys[i])
            return v
    else:
        def of(i):
            return sc[i] if sc is not None and i < len(sc) else None
    return of


def _num(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if _m.isfinite(v) else None


def fuse_groups(smis, keys, scores, forms, dicts, top_n, min_covered=2):
    """[(idx, cols)] for every formula group (>= 2 members inside top_n) where at least one re-scorer covers
    >= min_covered members; cols[0] = ranker scores, cols[1:] = one value list per re-scorer (None = missing)."""
    m = min(int(top_n), len(smis))
    groups = {}
    for i in range(m):
        groups.setdefault(forms[i], []).append(i)
    gets = [_gl_get(smis, keys, d) if d else None for d in dicts]
    out = []
    for idx in groups.values():
        if len(idx) < 2:
            continue
        cols = [[_num(scores[i]) for i in idx]]
        for g in gets:
            cols.append([_num(g(i)) for i in idx] if g else [None] * len(idx))
        if not any(sum(v is not None for v in c) >= max(2, min_covered) for c in cols[1:]):
            continue
        out.append((idx, cols))
    return out


def _sd(vals):
    xs = [v for v in vals if v is not None]
    if len(xs) < 2:
        return None
    mu = sum(xs) / len(xs)
    sd = _m.sqrt(sum((x - mu) ** 2 for x in xs) / (len(xs) - 1))
    return sd if sd > 0 else None


def fit_scales(entries):
    """entries: [(smis, keys, scores, forms, dicts, top_n)] of one step. Returns one scale per column
    (median within-group std over all eligible groups)."""
    per = None
    for e in entries:
        for idx, cols in fuse_groups(*e):
            if per is None:
                per = [[] for _ in cols]
            for c, col in enumerate(cols):
                s = _sd(col)
                if s is not None:
                    per[c].append(s)
    if per is None:
        return None
    return [sorted(p)[len(p) // 2] if p else 1.0 for p in per]


def rerank_global(smis, keys, scores, forms, dicts, lams, top_n, scales):
    """Like gl_fuse.rerank_multi, but each column is centred in the group and divided by its global scale."""
    order = list(range(len(smis)))
    if not scales:
        return order
    for idx, cols in fuse_groups(smis, keys, scores, forms, dicts, top_n):
        fused = [0.0] * len(idx)
        for c, col in enumerate(cols):
            xs = [v for v in col if v is not None]
            if len(xs) < 2:
                continue
            mu = sum(xs) / len(xs)
            w = 1.0 if c == 0 else float(lams[c - 1])
            for k, v in enumerate(col):
                if v is not None:
                    fused[k] += w * (v - mu) / scales[c]
        new = [idx[k] for k in sorted(range(len(idx)), key=lambda k: (-round(fused[k] / 1e-9), k))]
        for slot, src in zip(idx, new):
            order[slot] = src
    return order


FUSE_MODE = CFG['FUSE_MODE']
print('v45 isomer re-scoring fusion mode:', FUSE_MODE)


# ===== part 13 of 22 =====
BASE_ICE = True          # v19/v20: False = ICEBERG re-scoring of the base list switched off (PubChem-list ICEBERG kept)
# ICEBERG post-ranker isomer re-scoring (casmi26-iceberg). Optional: any failure keeps the ranker order.
import gc
ICE_SCORES, ice_stats = {}, dict(molecules=0, changed_top25=0, changed_top1=0)
BASE_TAIL = {}
try:
    ICE_PKG = os.path.dirname(find('casmi26-iceberg/**/ice_runner.py'))
    sys.path.append(ICE_PKG)
    import fuse as ice_fuse
    del V, E, bank; gc.collect(); torch.cuda.empty_cache()
    # priority: molecules without a library-level match first (class 1 rarely changes), then the rest
    mids = sorted(BASE, key=lambda m: BASE[m][2])
    def _icand(smis_, forms_, top_n=40):     # v54 GL_ALLCAND: every listed candidate, else same-formula groups only
        if CFG['GL_ALLCAND']:
            return list(dict.fromkeys(smis_[:min(int(top_n), len(smis_))]))
        return ice_fuse.ice_candidates(smis_, forms_, top_n)
    cands = {m: (_icand(BASE[m][0], BASE[m][4], TOPN) if BASE_ICE else []) for m in mids}
    if ENG:                              # ADDED (ICE_UNION): also score our engine's candidates (same-formula groups
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula as _CMF   # formed over the v4g top-N + engine top-40)
        from rdkit import Chem as _Ch
        def _f2(s):
            try:
                return _CMF(_Ch.MolFromSmiles(s))
            except Exception:
                return s
        n_add = 0
        for m in mids:
            e = ENG.get(str(m))
            if not e or not e.get('smiles'):
                continue
            bs, bk, bf = list(BASE[m][0][:TOPN]), set(BASE[m][1][:TOPN]), list(BASE[m][4][:TOPN])
            es = [s for s, k in zip(e['smiles'][:40], e['keys'][:40]) if k not in bk]
            ef = [_f2(s) for s in es]
            extra = _icand(bs + es, bf + ef, len(bs) + len(es))
            before = len(cands.get(m, []))
            cands[m] = list(dict.fromkeys(list(cands.get(m, [])) + extra))
            n_add += len(cands[m]) - before
        print('ICE_UNION: engine candidates added to ICE input:', n_add, flush=True)
    if ICE_PC:                          # also the PubChem-only list of molecules the v3.6 gate may use (lib_max < LIB_TAU)
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula
        from rdkit import Chem as _Chem
        def _form(s):
            try:
                return CalcMolFormula(_Chem.MolFromSmiles(s))
            except Exception:
                return s
        for m in mids:
            p = PC.get(m) if isinstance(PC, dict) else None
            if p and p.get('pc') and BASE[m][2] < LIB_TAU:
                p['pc_form'] = [_form(x) for x in p['pc']]
                extra = _icand(p['pc'], p['pc_form'], 25)
                cands[m] = list(dict.fromkeys(list(cands.get(m, [])) + extra))
    cands = {m: c for m, c in cands.items() if c}
    items = ice_fuse.build_ice_input(te, cands)
    print('ICE input molecules', len(items), 'candidates', sum(len(it['cands']) for it in items), f'{time.time()-T0:.0f}s', flush=True)
    # v45: ICEBERG coverage control. items are in lib_max order (lowest first). Only the selected molecules go to
    # ICEBERG; the others keep {smiles: None} entries, exactly like molecules the time budget did not reach (public v44:
    # 300 s -> ~70 molecules), so GLACIER still re-scores them in the final list.
    _lm = {str(m): BASE[m][2] for m in BASE}
    ice_items = [it for it in items if it['spectra'] and _lm.get(it['mid'], 0.0) < CFG['ICE_GATE_TAU']]
    if CFG['ICE_NOGL']:                  # v51: only molecules GLACIER cannot score (no [M+H]+ spectrum)
        ice_items = [it for it in items if it['spectra'] and not any(s.get('adduct') == '[M+H]+' for s in it['spectra'])]
    if CFG['ICE_MH_ONLY']:                 # v45: like GLACIER, ICEBERG sees [M+H]+ spectra only
        ice_items = [dict(it, spectra=[s for s in it['spectra'] if s.get('adduct') == '[M+H]+']) for it in ice_items]
        ice_items = [it for it in ice_items if it['spectra']]
    if CFG['ICE_MAX_MOLS'] > 0:
        ice_items = ice_items[:CFG['ICE_MAX_MOLS']]
    print('v45 ICE coverage: molecules sent', len(ice_items), 'of', len(items), '| max lib_max sent',
          round(max([_lm.get(it['mid'], 0.0) for it in ice_items] or [0.0]), 3), flush=True)
    ICE_SCORES = ice_fuse.run_ice(ICE_PKG, ice_items, workdir='/kaggle/working/ice_work', device='cuda', budget_s=ICE_BUDGET,
                                  site='/kaggle/working/ice_site')
    for it in items:
        ICE_SCORES.setdefault(it['mid'], {c: None for c in it['cands']})
    meta_f = '/kaggle/working/ice_work/ice_out.json.meta.json'
    if os.path.exists(meta_f):
        print('ICE meta', open(meta_f).read()[:1500])
except Exception as e:
    print('ICE FAILED -> ranker order kept:', repr(e))
# v4h: GLACIER third re-scoring term (casmi26-glacier) on the SAME runner input; any GLACIER failure -> v4g (ICE only)
GL_SCORES, gl_stats, GL_LAM, GL_BUDGET = {}, dict(molecules=0, changed_vs_ice_top25=0, changed_vs_ice_top1=0), CFG['GL_LAM'], CFG['GL_BUDGET']
try:
    GL_PKG = os.path.dirname(find('casmi26-glacier/**/gl_runner.py'))
    sys.path.append(GL_PKG)
    import gl_fuse
    gc.collect(); torch.cuda.empty_cache()   # ICE ran in its own (finished) process; free the notebook's cached GPU memory
    def _gl_spectra(it):                 # v29: GLACIER on [M+H]+ only (v27: +0.006); v52 GL_NOMH: [M+Na]+ if no [M+H]+
        mh = [s for s in it['spectra'] if s.get('adduct') == '[M+H]+']
        if mh or not CFG['GL_NOMH']:
            return mh
        return [s for s in it['spectra'] if s.get('adduct') == '[M+Na]+']
    gl_items = [dict(it, spectra=_gl_spectra(it)) for it in items]
    gl_items = [it for it in gl_items if it['spectra']]
    print('v29 GLACIER [M+H]+ only: molecules', len(gl_items), 'of', len(items))
    GL_SCORES = gl_fuse.run_gl(GL_PKG, gl_items, workdir='/kaggle/working/gl_work', device='cuda', budget_s=GL_BUDGET,
                               site='/kaggle/working/ice_site', wheels=os.path.join(ICE_PKG, 'wheels'))
    meta_f = '/kaggle/working/gl_work/gl_out.json.meta.json'
    print('GL meta', open(meta_f).read()[:1500] if os.path.exists(meta_f) else 'missing')
except Exception as e:
    GL_SCORES = {}
    print('GL FAILED -> v4g behaviour (ICE only):', repr(e))
def gl_of(m):
    g = GL_SCORES.get(str(m), {}) if isinstance(GL_SCORES, dict) else {}
    return g if isinstance(g, dict) and any(v is not None for v in g.values()) else {}
def gl_rerank(order0, smis, keys, scs, forms, ice, gl, top_n, tag=''):
    # z(scs) + ICE_LAM z(ice) + GL_LAM z(gl) in the same slots; no GL scores / any failure -> order0 (= v4g order)
    if not gl:
        return order0
    try:
        o = gl_fuse.rerank_multi(smis, keys, scs, forms, [ice, gl], [ICE_LAM, GL_LAM], top_n=top_n)
    except Exception as e:
        print('gl rerank failed', tag, repr(e)); return order0
    for k, v in (('molecules', 1), ('changed_vs_ice_top25', int(o[:25] != order0[:25])), ('changed_vs_ice_top1', int(o[:1] != order0[:1]))):
        gl_stats[tag + k] = gl_stats.get(tag + k, 0) + v
    return o
SCALES_BASE = None
if FUSE_MODE == 'global':                 # v45: one scale per column over all base lists (see c14b)
    _ent = []
    for m in BASE:
        _s, _k, _lm0, _sc, _f = BASE[m]
        _ice = ICE_SCORES.get(str(m), {}) if ICE_SCORES else {}
        if BASE_ICE and ((_ice and any(v is not None for v in _ice.values()) and not CFG['ICE_NOGL']) or (CFG['GL_BASE'] and gl_of(m))):
            _ent.append((_s, _k, _sc, _f, [_ice, gl_of(m)], TOPN))
    SCALES_BASE = fit_scales(_ent)
    print('v45 global fusion scales (base lists; ranker, ICEBERG, GLACIER):', SCALES_BASE, '| lists', len(_ent))
    _ent = []
    for m in BASE:
        _p = PC.get(m) if (ICE_PC and isinstance(PC, dict)) else None
        _ice = ICE_SCORES.get(str(m), {}) if ICE_SCORES else {}
        if _p and _p.get('pc_form') and _ice:
            _ent.append((_p['pc'], _p['pc_keys'], _p['pc_fz'], _p['pc_form'], [_ice, gl_of(m)], 25))
    SCALES_PC = fit_scales(_ent)
    print('v45 global fusion scales (PubChem lists; f.z, ICEBERG, GLACIER):', SCALES_PC, '| lists', len(_ent))
for m in list(BASE):
    smis, keys, lib_max, scs, forms = BASE[m]
    ice = ICE_SCORES.get(str(m), {}) if ICE_SCORES else {}
    gl = gl_of(m)
    # v46: GL_BASE=1 -> GLACIER also re-orders the base list when ICEBERG gave no scores (ice_fuse.rerank is then a no-op)
    # v51: ICE_NOGL keeps the base lists as they are (public casmi-v14 / V18: BASE_ICE False); ICEBERG acts on the
    # PubChem list below and on the final fused list (c19) only
    if BASE_ICE and ((ice and any(v is not None for v in ice.values()) and not CFG['ICE_NOGL']) or (CFG['GL_BASE'] and gl)):
        try:
            if FUSE_MODE == 'global':
                order = rerank_global(smis, keys, scs, forms, [ice, gl], [ICE_LAM, GL_LAM], TOPN, SCALES_BASE)
            else:
                order = ice_fuse.rerank(smis, keys, scs, forms, ice, lam=ICE_LAM, top_n=TOPN)
                order = gl_rerank(order, smis, keys, scs, forms, ice, gl, TOPN)
            s2 = [smis[i] for i in order]; k2 = [keys[i] for i in order]
            ice_stats['molecules'] += 1
            ice_stats['changed_top25'] += int(s2[:25] != smis[:25]); ice_stats['changed_top1'] += int(bool(s2) and s2[0] != smis[0])
            smis, keys = s2, k2
        except Exception as e:
            print('rerank failed', m, repr(e))
    BASE_TAIL[m] = list(smis[25:])      # v50: ranks 26-TOPN of the base list (METRIC_TAIL fills free slots from them)
    BASE[m] = (smis[:25], keys[:25], lib_max)
    p = PC.get(m) if (ICE_PC and isinstance(PC, dict)) else None
    if p and p.get('pc_form') and ice:
        try:                             # re-order the PubChem list by z(f.z) + lam z(ice) inside same-formula groups;
            if FUSE_MODE == 'global':
                o = rerank_global(p['pc'], p['pc_keys'], p['pc_fz'], p['pc_form'], [ice, gl], [ICE_LAM, GL_LAM], 25, SCALES_PC)
            else:
                o = ice_fuse.rerank(p['pc'], p['pc_keys'], p['pc_fz'], p['pc_form'], ice, lam=ICE_LAM, top_n=25)
                o = gl_rerank(o, p['pc'], p['pc_keys'], p['pc_fz'], p['pc_form'], ice, gl, 25, 'pc_')
            fz0 = p['pc_fz'][0]          # the gate keeps using the ORIGINAL top f.z (rel), so gate decisions are unchanged
            p['pc'] = [p['pc'][i] for i in o]; p['pc_keys'] = [p['pc_keys'][i] for i in o]
            if p.get('pc_pop') and len(p['pc_pop']) == len(o):
                p['pc_pop'] = [p['pc_pop'][i] for i in o]      # v31: keep popularity aligned with the re-ordered list
            p['pc_fz'] = [fz0] + [p['pc_fz'][i] for i in o][1:]
            ice_stats['pc_changed'] = ice_stats.get('pc_changed', 0) + int(o[:1] != [0])
        except Exception as e:
            print('pc rerank failed', m, repr(e))
print('ICE rerank stats', ice_stats, f'{time.time()-T0:.0f}s')
print('GL rerank stats', gl_stats, f'{time.time()-T0:.0f}s')

# ===== part 14 of 22 =====
# v52: MetFrag-lite re-scorer for molecules no forward simulator covers (no GLACIER and no ICEBERG scores, mostly
# negative-mode only). frag_rescore.py below is the public huseyinemreaksoy module, verbatim (FRAG_MODE 'gap' there).
# FRAG_GAP_LAM = 0: the module is loaded but never used.
import types
FRAG_SRC = r'''"""Untrained MetFrag-lite re-scorer: how much MS/MS intensity a candidate's <=2-bond-cleavage fragments explain.

Independent of pv.py (same idea as pv.fragment_masses / explain_score_adduct, new code): enumerate the neutral masses
of the connected pieces left after removing 1 or 2 bonds of the heavy-atom graph (implicit H stay on their atom),
remember the fewest cleavages that give each mass, then match every peak against
`neutral fragment + dh*H + charge carrier` for dh in `h_shifts` and the carriers the precursor adduct allows.
A peak's credit is the weight of its cheapest explanation (1 for 0/1 cleavages, `w2` for 2, `w3` for 3),
and a spectrum's score is the credited share of its (weighted) intensity. Defaults follow the forum ablation on a
241-structure same-formula isomer panel (+0.065 MRR over the common baseline): w2=0.6, linear intensity,
tol 0.005 Da, H shifts -2..+3, at most 2 cleavages. `BASELINE_CFG` is the common/pv.py-style setting.

    score_molecule(spectra, cand_smiles, cfg=None, cache=None) -> list[float | None]

`spectra`: list of dicts {mz: ndarray, it: ndarray (base peak = 1), adduct: str, prec: float, mode: +1/-1}.
Returns one score per candidate (mean over the spectra that have peaks; higher = better), None if the SMILES does
not parse. Fragment masses are cached per SMILES in `cache` (a dict; pass one in to reuse it across molecules).
The enumeration is numba-compiled when numba is importable (pure-Python fallback otherwise, ~100x slower).
"""
from __future__ import annotations

import numpy as np

# monoisotopic masses (same values as pv.AMU); other elements come from RDKit's periodic table
AMU = {'C': 12.0, 'H': 1.00782503207, 'N': 14.0030740048, 'O': 15.9949146196, 'P': 30.97376163,
       'S': 31.97207100, 'F': 18.99840322, 'Cl': 34.96885268, 'Br': 78.9183371, 'I': 126.904473,
       'Na': 22.9897692809, 'K': 38.96370668, 'Si': 27.9769265325, 'B': 11.0093054, 'Se': 79.9165213}
H = AMU['H']
E = 0.00054857990
PROTON = H - E
H2O = 2 * H + AMU['O']
NH4 = AMU['N'] + 4 * H
FORMATE = AMU['C'] + 2 * H + 2 * AMU['O']

# charge carriers a fragment ion may keep, per precursor adduct (added to the neutral fragment mass)
CARRIERS = {
    '[M+H]+': (PROTON,), '[M-H2O+H]+': (PROTON,), '[M-2H2O+H]+': (PROTON,),
    '[M+NH4]+': (PROTON, NH4 - E), '[M+Na]+': (PROTON, AMU['Na'] - E), '[M+K]+': (PROTON, AMU['K'] - E),
    '[M-H]-': (-PROTON,), '[M-H2O-H]-': (-PROTON,), '[M+CH2O2-H]-': (-PROTON, FORMATE - PROTON),
    '[M+Cl]-': (-PROTON, AMU['Cl'] + E),
}

DEFAULT_CFG = dict(
    w1=1.0,                      # credit for a peak explained by the precursor or a 1-bond cleavage
    w2=0.6,                      # credit for a peak only explained by a 2-bond cleavage
    w3=0.3,                      # credit for 3-bond cleavages (only used when max_breaks=3)
    intensity='linear',          # 'linear' | 'sqrt' | a float power applied to `it`
    mz_power=0.0,                # extra peak weight (mz / prec) ** mz_power (0 = off)
    tol=0.005,                   # absolute m/z tolerance, Da
    h_shifts=tuple(range(-2, 4)),  # hydrogen shifts dh applied to neutral fragments (-2..+3)
    max_breaks=2,                # bond cleavages per fragment (1..3)
    max_bonds_2=100,             # above this many bonds only 1-bond cleavages are enumerated (cost cap)
    max_bonds_3=40,              # above this many bonds 3-bond cleavages are skipped
)
# the common baseline (pv.py-style): all cleavages equal, sqrt intensity, 0.01 Da, H shifts -2..+2
BASELINE_CFG = dict(DEFAULT_CFG, w2=1.0, intensity='sqrt', tol=0.01, h_shifts=tuple(range(-2, 3)))


def resolve_cfg(cfg=None):
    """DEFAULT_CFG updated with `cfg` (unknown keys raise, so typos in variants do not pass silently)."""
    out = dict(DEFAULT_CFG)
    for k, v in (cfg or {}).items():
        if k not in out:
            raise KeyError(f'frag_rescore: unknown cfg key {k!r}')
        out[k] = v
    out['h_shifts'] = tuple(int(d) for d in out['h_shifts'])
    if not 1 <= int(out['max_breaks']) <= 3:
        raise ValueError('frag_rescore: max_breaks must be 1, 2 or 3')
    return out


# ---------------------------------------------------------------------------------------------------------------
# fragment enumeration (numba kernel with a pure-Python fallback: same source)
# ---------------------------------------------------------------------------------------------------------------
def _find(parent, a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


def _emit_components(n, w, ea, eb, removed, parent, acc, out_m, out_k, cnt, k):
    """Union the kept bonds; if the graph splits, append each piece's mass with cleavage count k."""
    for a in range(n):
        parent[a] = a
        acc[a] = 0.0
    ncomp = n
    for e in range(ea.shape[0]):
        if removed[e]:
            continue
        ra = _find(parent, ea[e])
        rb = _find(parent, eb[e])
        if ra != rb:
            parent[ra] = rb
            ncomp -= 1
    if ncomp < 2:
        return cnt
    for a in range(n):
        r = _find(parent, a)
        acc[r] += w[a]
    for a in range(n):
        if parent[a] == a:
            out_m[cnt] = acc[a]
            out_k[cnt] = k
            cnt += 1
    return cnt


def _enumerate(n, w, ea, eb, max_breaks, base_components):
    """All piece masses after removing 1..max_breaks bonds (k = number removed); row 0.. are the intact pieces."""
    nb = ea.shape[0]
    n2 = nb * (nb - 1) // 2 if max_breaks >= 2 else 0
    n3 = nb * (nb - 1) * (nb - 2) // 6 if max_breaks >= 3 else 0
    cap = base_components + (base_components + 1) * nb + (base_components + 2) * n2 + (base_components + 3) * n3
    out_m = np.empty(cap, np.float64)
    out_k = np.empty(cap, np.int8)
    parent = np.empty(n, np.int64)
    acc = np.empty(n, np.float64)
    removed = np.zeros(nb, np.bool_)
    cnt = 0
    for i in range(nb):
        removed[i] = True
        cnt = _emit_components(n, w, ea, eb, removed, parent, acc, out_m, out_k, cnt, 1)
        if max_breaks >= 2:
            for j in range(i + 1, nb):
                removed[j] = True
                cnt = _emit_components(n, w, ea, eb, removed, parent, acc, out_m, out_k, cnt, 2)
                if max_breaks >= 3:
                    for l in range(j + 1, nb):
                        removed[l] = True
                        cnt = _emit_components(n, w, ea, eb, removed, parent, acc, out_m, out_k, cnt, 3)
                        removed[l] = False
                removed[j] = False
        removed[i] = False
    return out_m[:cnt], out_k[:cnt]


try:  # numba is on the Kaggle image and in requirements.txt; NUMBA_CACHE_DIR is set by nb/01_setup.py
    from numba import njit
    _find = njit(cache=True, nogil=True)(_find)
    _emit_components = njit(cache=True, nogil=True)(_emit_components)
    _enumerate = njit(cache=True, nogil=True)(_enumerate)
    HAVE_NUMBA = True
except Exception:  # pragma: no cover - fallback path
    HAVE_NUMBA = False


def mol_graph(smi):
    """(atom masses incl. implicit H, bond begin idx, bond end idx, n connected pieces) or None if unparsable."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    try:
        m = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi else None
    except Exception:
        m = None
    if m is None or m.GetNumAtoms() == 0:
        return None
    pt = Chem.GetPeriodicTable()
    w = np.empty(m.GetNumAtoms(), np.float64)
    for a in m.GetAtoms():
        s = a.GetSymbol()
        am = AMU.get(s)
        if am is None:
            am = pt.GetMostCommonIsotopeMass(s)
        w[a.GetIdx()] = am + a.GetTotalNumHs() * H
    ea = np.array([b.GetBeginAtomIdx() for b in m.GetBonds()], np.int64)
    eb = np.array([b.GetEndAtomIdx() for b in m.GetBonds()], np.int64)
    return w, ea, eb, len(Chem.GetMolFrags(m))


def fragment_levels(smi, max_breaks=2, max_bonds_2=100, max_bonds_3=40):
    """Sorted neutral fragment masses grouped by the fewest cleavages that produce them: [k=0, k=1, ..., k=max].

    k=0 holds the intact molecule (sum of its pieces, and each piece if the SMILES has several). None if the
    SMILES does not parse.
    """
    g = mol_graph(smi)
    if g is None:
        return None
    w, ea, eb, npieces = g
    nb = len(ea)
    mb = int(max_breaks)
    if mb >= 3 and nb > max_bonds_3:
        mb = 2
    if mb >= 2 and nb > max_bonds_2:
        mb = 1
    levels = [np.array([w.sum()])]
    if npieces > 1:  # salts / mixtures: each intact piece also counts as uncleaved
        from rdkit import Chem
        m = Chem.MolFromSmiles(smi)
        levels = [np.unique(np.concatenate([[w.sum()], [w[list(ix)].sum() for ix in Chem.GetMolFrags(m)]]))]
    if nb == 0:
        return levels + [np.zeros(0) for _ in range(int(max_breaks))]
    fm, fk = _enumerate(len(w), w, ea, eb, mb, npieces)
    fm = np.concatenate([levels[0], fm])
    fk = np.concatenate([np.zeros(len(levels[0]), np.int8), fk])
    key = np.round(fm, 5)
    order = np.lexsort((fk, key))                  # by mass, then fewest cleavages first
    key, fm, fk = key[order], fm[order], fk[order]
    first = np.ones(len(key), bool)
    first[1:] = key[1:] != key[:-1]
    fm, fk = fm[first], fk[first]
    return [np.sort(fm[fk == k]) for k in range(int(max_breaks) + 1)]


# ---------------------------------------------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------------------------------------------
def _carriers(adduct, mode):
    c = CARRIERS.get(adduct)
    if c is not None:
        return c
    if isinstance(adduct, str) and adduct.endswith('-'):
        return (-PROTON,)
    if isinstance(adduct, str) and adduct.endswith('+'):
        return (PROTON,)
    return (PROTON,) if (mode or 1) > 0 else (-PROTON,)


def _prep_spectrum(s, c):
    """Peak weights and the neutral masses each peak would correspond to, for every (carrier, dh) pair."""
    mz = np.asarray(s.get('mz', ()), np.float64).ravel()
    it = np.asarray(s.get('it', ()), np.float64).ravel()
    n = min(len(mz), len(it))
    mz, it = mz[:n], it[:n]
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
    mz, it = mz[ok], it[ok]
    if len(mz) == 0:
        return None
    p = c['intensity']
    iw = it if p == 'linear' else np.sqrt(it) if p == 'sqrt' else it ** float(p)
    if c['mz_power']:
        prec = float(s.get('prec') or mz.max())
        iw = iw * (mz / prec) ** float(c['mz_power'])
    tot = iw.sum()
    if not tot > 0:
        return None
    shifts = np.array([car + dh * H for car in _carriers(s.get('adduct'), s.get('mode')) for dh in c['h_shifts']])
    q = (mz[None, :] - shifts[:, None]).ravel()  # neutral mass needed, per (shift, peak)
    return iw / tot, q, len(shifts), len(mz)


def _score_spectrum(levels, weights, prep, tol):
    iw, q, ns, npk = prep
    best = np.zeros(npk)
    for arr, wt in zip(levels, weights):
        if len(arr) == 0 or wt <= 0:
            continue
        a = np.searchsorted(arr, q - tol, 'left')
        b = np.searchsorted(arr, q + tol, 'right')
        hit = (b > a).reshape(ns, npk).any(axis=0)
        best = np.where(hit & (wt > best), wt, best)
    return float(iw @ best)


def candidate_levels(smi, cfg=None, cache=None):
    """Cached fragment_levels for one SMILES under `cfg` (only the enumeration keys matter)."""
    return _levels_cached(smi, resolve_cfg(cfg), cache)


def _levels_cached(smi, c, cache):
    key = (smi, int(c['max_breaks']), int(c['max_bonds_2']), int(c['max_bonds_3']))
    if cache is not None and key in cache:
        return cache[key]
    try:
        lv = fragment_levels(smi, c['max_breaks'], c['max_bonds_2'], c['max_bonds_3'])
    except Exception:
        lv = None
    if cache is not None:
        cache[key] = lv
    return lv


def score_molecule(spectra, cand_smiles, cfg=None, cache=None):
    """One score per candidate: mean explained-intensity share over the molecule's spectra (None: unparsable)."""
    c = resolve_cfg(cfg)
    cache = {} if cache is None else cache
    weights = [1.0, float(c['w1']), float(c['w2']), float(c['w3'])][: int(c['max_breaks']) + 1]
    preps = [p for p in (_prep_spectrum(s, c) for s in (spectra or [])) if p is not None]
    tol = float(c['tol'])
    out = []
    for smi in cand_smiles:
        lv = _levels_cached(smi, c, cache)
        if lv is None:
            out.append(None)
            continue
        if not preps:
            out.append(0.0)
            continue
        out.append(float(np.mean([_score_spectrum(lv, weights, p, tol) for p in preps])))
    return out


def warmup():
    """Compile the numba kernel once (a few seconds) so the first real molecule is not charged for it."""
    fragment_levels('CCOC(=O)c1ccccc1O')
    return HAVE_NUMBA
'''
frag_rescore = types.ModuleType('frag_rescore'); frag_rescore.__file__ = '<frag_rescore>'
exec(compile(FRAG_SRC, 'frag_rescore.py', 'exec'), frag_rescore.__dict__); sys.modules['frag_rescore'] = frag_rescore
FRAG_CACHE, SPEC_OF = {}, {}
if CFG['FRAG_GAP_LAM'] > 0 or CFG['FRAG_ALL_LAM'] > 0:
    for _mid, _sub in te.groupby('molecule_id', sort=False):
        SPEC_OF[str(_mid)] = [dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                                   adduct=r.adduct, prec=float(r.precursor_mz), mode=1 if r.ionization_mode == 'positive' else -1)
                              for r in _sub.itertuples()][:16]
    try:
        frag_rescore.warmup()
    except Exception as _e:
        print('frag warmup failed', repr(_e))
print('v52 frag gap re-score: lam', CFG['FRAG_GAP_LAM'], '| molecules with spectra', len(SPEC_OF))


# ===== part 15 of 22 =====
# gated PubChem merge (v3.6, unchanged) -> submission.csv
def merge(base, base_keys, pc, pc_keys, slots, n=25):
    bk = set(base_keys)
    pcs = [s for s, k in zip(pc, pc_keys) if k not in bk]
    out, bi, pj = [], 0, 0
    for pos in range(1, n + 1):
        if pos in slots and pj < len(pcs):
            out.append(pcs[pj]); pj += 1
        elif bi < len(base):
            out.append(base[bi]); bi += 1
        elif pj < len(pcs):
            out.append(pcs[pj]); pj += 1
    return out
def promote(base, base_keys, pc, pc_keys, slots, n=25):
    # v47 (public b417 / V18): the top PubChem-only guess leads; every other entry keeps its usual merge slot
    usual = merge(base, base_keys, pc, pc_keys, slots, n=n)
    if not pc:
        return usual
    return ([pc[0]] + [x for x in usual if x != pc[0]])[:n]
def promo_fires(p, rel):
    S, pop = p.get('S'), float(p.get('top_pop') or 0.0)
    return bool((S is not None and float(S) > CFG['PROMO_S_TAU'] and pop >= CFG['PROMO_POP_TAU'])
                or rel > CFG['PROMO_REL_TAU'])
_b, _bk, _p, _pk = ['A', 'B', 'C'], ['ka', 'kb', 'kc'], ['X', 'Y'], ['kx', 'ky']
assert merge(_b, _bk, _p, _pk, [2, 4]) == ['A', 'X', 'B', 'Y', 'C']
assert promote(_b, _bk, _p, _pk, [2, 4]) == ['X', 'A', 'B', 'Y', 'C']
assert promote(_b, _bk, [], [], [2, 4]) == ['A', 'B', 'C']
print('v47 promotion: S_TAU', CFG['PROMO_S_TAU'], 'POP_TAU', CFG['PROMO_POP_TAU'], 'REL_TAU', CFG['PROMO_REL_TAU'], '| self-test OK')
rows, stats = [], dict(untouched=0, gentle=0, aggressive=0, no_pc=0, promoted=0, promo_error=0)
for mid in te.molecule_id.unique():
    smis, keys, lib_max = BASE.get(mid, ([], [], 0.0))
    p = PC.get(mid)
    if p is None or not p['pc']:
        stats['no_pc'] += 1; final = smis
    elif lib_max >= LIB_TAU:
        stats['untouched'] += 1; final = smis
    else:
        rel = (p['fz_top'] if p.get('fz_top') is not None else p['pc_fz'][0]) - p['best_pool_fz'] if np.isfinite(p['best_pool_fz']) else 1e9
        slots = SLOTS_AGG if rel > REL_TH else SLOTS_GENTLE
        stats['aggressive' if rel > REL_TH else 'gentle'] += 1
        final = merge(smis, keys, p['pc'], p['pc_keys'], slots)
        try:
            if promo_fires(p, rel):
                final = promote(smis, keys, p['pc'], p['pc_keys'], slots); stats['promoted'] += 1
        except Exception as _e:          # any failure keeps the usual merge
            stats['promo_error'] += 1
    if not final: final = ['CCO']
    rows.append((mid, ';'.join(final[:25])))
print('merge stats', stats)
sub = pd.DataFrame(rows, columns=['molecule_id', 'smiles'])
samp = pd.read_csv(os.path.join(COMP, 'sample_submission.csv'))
sub = samp[['molecule_id']].merge(sub, on='molecule_id', how='left')
sub['smiles'] = sub['smiles'].fillna('CCO')
assert len(sub) == len(samp) and sub.molecule_id.is_unique and sub.smiles.notna().all()
assert sub.smiles.map(lambda s: len(s.split(';'))).max() <= 25
sub.to_csv('submission.csv', index=False)
json.dump(dict(secs=round(time.time() - T0), merge=stats, n_errors=n_err, families=MAN['families'],
               gpu=torch.cuda.get_device_name(0) if dev == 'cuda' else None), open('run_manifest.json', 'w'), indent=1)
print('done', sub.shape, f'{time.time()-T0:.0f}s')
sub.head()

# ===== part 16 of 22 =====

ALPHA, KRR = CFG['ALPHA'], CFG['KRR']
FINAL_POP_LAM = CFG['FINAL_POP_LAM']
POPK = {}
if FINAL_POP_LAM > 0:
    _ls = np.load(find('pool_lsid.npy')).astype(np.float64); _lp = np.load(find('pool_lpmid.npy')).astype(np.float64)
    _pk = pd.read_parquet(os.path.join(POOL_DIR, 'pool_meta.parquet'), columns=['key']).key.values
    assert len(_pk) == len(_ls)
    _pp = _ls + _lp
    if any(VEND_W):
        _pp = _pp + vend_bonus(np.load(find('pool_vflags.npy')), np.load(find('pool_nvend.npy')))
    POPK = dict(zip(_pk, _pp))
    _npc = 0
    for _p in (PC.values() if isinstance(PC, dict) else []):
        for _k, _v in zip(_p.get('pc_keys', []), _p.get('pc_pop', [])):
            if _k not in POPK:
                POPK[_k] = float(_v); _npc += 1
    print('v31 final popularity term: lam', FINAL_POP_LAM, '| pool keys', len(_pk), '| PubChem keys', _npc)
from rdkit.Chem.rdMolDescriptors import CalcMolFormula as _CMF2
from rdkit import Chem as _Ch2
def _form2(s):
    try:
        return _CMF2(_Ch2.MolFromSmiles(s))
    except Exception:
        return s
# v50: the OFFICIAL metric identity (metric notebook casmi-mean-reciprocal-rank, current version): stereochemistry is
# removed BEFORE tautomer canonicalisation, then InChIKey14 (+ heavy-atom composition, as public V1.1 / flexonafft).
# chem.score_key keeps stereo during canonicalisation, so two guesses the metric treats as one can get different keys.
from functools import lru_cache as _lru
from rdkit.Chem.MolStandardize import rdMolStandardize as _rms
_TAUT50 = _rms.TautomerEnumerator()
def _ik14_metric(smiles):
    if not isinstance(smiles, str):
        return None
    try:
        mol = _Ch2.MolFromSmiles(smiles)
        if mol is None:
            return None
        _Ch2.RemoveStereochemistry(mol)
        return _Ch2.MolToInchiKey(_TAUT50.Canonicalize(mol))[:14]
    except (ValueError, RuntimeError, TypeError):
        return None
def _heavy_comp(smiles):
    mol = _Ch2.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None
    c = {}
    for a in mol.GetAtoms():
        if a.GetSymbol() != 'H':
            c[a.GetSymbol()] = c.get(a.GetSymbol(), 0) + 1
    return tuple(sorted(c.items()))
@_lru(maxsize=200000)
def metric_identity(smiles):
    k = _ik14_metric(smiles)
    return (k, _heavy_comp(smiles)) if k else None
FUSION_OVERFLOW = {}                    # v50: fused-list ranks 26-40 per molecule (METRIC_TAIL)
def fuse2(v_smis, e_smis, e_keys, n=None, alpha=None, tail=None):
    alpha = ALPHA if alpha is None else alpha
    n = int(CFG['FUSE_N']) if n is None else n   # v51: 40 = v50; public casmi-v13: 80
    if CFG['METRIC_FUSE']:              # v50 (public flexonafft): one vote per metric identity per engine, compact ranks
        sc, rep = {}, {}
        for cands, w in ((v_smis, 1.0), (e_smis, alpha)):
            seen = set()
            for s in cands:
                k = metric_identity(s)
                if k is None or k in seen:
                    continue
                seen.add(k)
                sc[k] = sc.get(k, 0.0) + w / (KRR + len(seen)); rep.setdefault(k, s)
        if tail:                         # v53 CONS_BACKFILL: tail = base-list ranks 26.. (engine-1 order)
            _v = {metric_identity(s) for s in v_smis}; _e = {metric_identity(s) for s in e_smis}; _add = set()
            for r_, s in enumerate(tail, 26):
                k = metric_identity(s)
                if k is None or k in _v or k not in _e or k in _add:
                    continue
                _add.add(k); sc[k] = sc.get(k, 0.0) + 1.0 / (KRR + r_)
        order = sorted(sc, key=lambda k: -sc[k])[:n]
        smis = [rep[k] for k in order]
        return smis, [chem.score_key(s) or s for s in smis], [sc[k] for k in order]
    sc, smi_of = {}, {}
    for r, s in enumerate(v_smis, 1):
        k = chem.score_key(s) or s
        sc[k] = sc.get(k, 0.0) + 1.0 / (KRR + r); smi_of.setdefault(k, s)
    for r, (s, k) in enumerate(zip(e_smis, e_keys), 1):
        if not k:
            continue
        sc[k] = sc.get(k, 0.0) + alpha / (KRR + r); smi_of.setdefault(k, s)
    order = sorted(sc, key=lambda k: -sc[k])[:n]
    return [smi_of[k] for k in order], order, [sc[k] for k in order]
def _libmax(mid):                       # v48: lib_max of the molecule (c15 stores it as BASE[mid][2])
    b = BASE.get(mid, BASE.get(str(mid)))
    return float(b[2]) if b is not None else 0.0
def _alpha_of(lm):                      # v48 (public Apex v180): stronger engine-2 vote when the library match is weak
    return CFG['ALPHA_LOW'] if CFG['ALPHA_LOW'] > 0 and lm < CFG['ALPHA_LOW_TAU'] else ALPHA
def _diversify(smis, keys, forms, gl, start=7, cap=5, zgap=0.5):
    """v48 (public Apex v180): in ranks 8-25 keep at most `cap` structures of a formula whose GLACIER top-2 z-gap
    is under `zgap` (an unresolved isomer cluster); the extra members move behind the rest, order otherwise kept."""
    n = len(smis)
    if n <= start or not isinstance(gl, dict) or not gl:
        return smis, keys
    byf = {}
    for i, f in enumerate(forms):
        byf.setdefault(f, []).append(i)
    uncertain = set()
    for f, idx in byf.items():
        vals = []
        for i in idx:
            v = gl.get(smis[i])
            if v is None:
                v = gl.get(keys[i])
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if fv == fv:
                vals.append(fv)
        if len(vals) < 2:
            uncertain.add(f)
            continue
        a = np.asarray(vals, np.float64)
        sd = float(a.std(ddof=1))
        if sd < 1e-12:
            uncertain.add(f)
            continue
        z = np.sort((a - a.mean()) / sd)
        if float(z[-1] - z[-2]) < zgap:
            uncertain.add(f)
    cnt, kept, rest = {}, [], []
    for i in range(n):
        f = forms[i] if i < len(forms) else ''
        if i >= start and f in uncertain and cnt.get(f, 0) >= cap:
            rest.append(i)
        else:
            kept.append(i)
            cnt[f] = cnt.get(f, 0) + 1
    order = kept + rest
    return [smis[i] for i in order], [keys[i] for i in order]
def _take(o, *lists):                   # re-order several aligned lists by the same index order
    return [[l[i] for i in o] for l in lists]

if ENG:
    v4 = pd.read_csv('submission.csv')
    changed = n_ice = 0; out = []
    n48 = dict(lib_shield=0, cons_shield=0, alpha_low=0, diversified=0, backfilled=0, frag=0, frag_all=0, xform=0)
    SCALES_FINAL = None
    if FUSE_MODE == 'global' and not FINAL_POP_LAM > 0:   # v45: one scale per column over all fused lists (c14b)
        _ent = []
        for mid, s in zip(v4.molecule_id, v4.smiles):
            _vs = [x for x in s.split(';') if x and x != 'CCO']
            _e = ENG.get(str(mid))
            _ice = ICE_SCORES.get(str(mid), {}) if isinstance(ICE_SCORES, dict) else {}
            if _e and _e['smiles'] and _ice:
                _fsm, _fk, _fsc = fuse2(_vs, _e['smiles'], _e['keys'], alpha=_alpha_of(_libmax(mid)))
                _ent.append((_fsm, _fk, _fsc, [_form2(x) for x in _fsm], [_ice, gl_of(mid)], len(_fsm)))
        SCALES_FINAL = fit_scales(_ent)
        print('v45 global fusion scales (final lists; RRF, ICEBERG, GLACIER):', SCALES_FINAL, '| lists', len(_ent))
    for mid, s in zip(v4.molecule_id, v4.smiles):
        vs = [x for x in s.split(';') if x and x != 'CCO']
        e = ENG.get(str(mid))
        if e and e['smiles']:
            lm = _libmax(mid)
            alpha = _alpha_of(lm)
            n48['alpha_low'] += int(alpha != ALPHA)
            # v48 shields (public Apex v180): the merged engine-1 top stays first when it is a library hit or when
            # engine 2 has the same top-1 structure; fusion and GLACIER may still re-order everything below it
            shield, shield_kind = None, None
            if vs and CFG['SHIELD_LIB'] and lm >= LIB_TAU:
                shield, shield_kind = vs[0], 'lib_shield'
            elif vs and CFG['SHIELD_CONS'] and e.get('keys') and chem.score_key(vs[0]) == e['keys'][0]:
                shield, shield_kind = vs[0], 'cons_shield'
            _tail = (BASE_TAIL.get(mid, BASE_TAIL.get(str(mid), [])) if CFG['CONS_BACKFILL'] and lm < LIB_TAU else None)
            fsm, fk, fsc = fuse2(vs, e['smiles'], e['keys'], alpha=alpha, tail=_tail)
            ice = ICE_SCORES.get(str(mid), {}) if isinstance(ICE_SCORES, dict) else {}
            _pops = [POPK.get(k) for k in fk] if FINAL_POP_LAM > 0 else None
            if _pops is not None and not ice:
                try:
                    o = gl_fuse.rerank_multi(fsm, fk, fsc, [_form2(x) for x in fsm], [_pops], [FINAL_POP_LAM], top_n=len(fsm))
                    fsm, fk, fsc = _take(o, fsm, fk, fsc)
                except Exception as ex:
                    print('final pop rerank failed', mid, repr(ex))
            if ice and SCALES_FINAL:
                try:
                    o = rerank_global(fsm, fk, fsc, [_form2(x) for x in fsm], [ice, gl_of(mid)], [ICE_LAM, GL_LAM],
                                      len(fsm), SCALES_FINAL)
                    n_ice += int(o[:25] != list(range(min(25, len(o)))))
                    fsm, fk, fsc = _take(o, fsm, fk, fsc)
                except Exception as ex:
                    print('fused global rerank failed', mid, repr(ex))
            elif ice:
                try:
                    o = ice_fuse.rerank(fsm, fk, fsc, [_form2(x) for x in fsm], ice, lam=ICE_LAM, top_n=len(fsm))
                    _g = gl_of(mid)
                    if _g:
                        o = gl_fuse.rerank_multi(fsm, fk, fsc, [_form2(x) for x in fsm], [ice, _g], [ICE_LAM, GL_LAM], top_n=len(fsm))
                    if _pops is not None:
                        o = gl_fuse.rerank_multi(fsm, fk, fsc, [_form2(x) for x in fsm], [ice, _g or {}, _pops], [ICE_LAM, GL_LAM, FINAL_POP_LAM], top_n=len(fsm))
                    n_ice += int(o[:25] != list(range(min(25, len(o)))))
                    fsm, fk, fsc = _take(o, fsm, fk, fsc)
                except Exception as ex:
                    print('fused ICE rerank failed', mid, repr(ex))
            if CFG['FRAG_GAP_LAM'] > 0 and len(fsm) > 1 and not gl_of(mid) and not (ice and any(v is not None for v in ice.values())):
                try:                     # v52: no simulator covers this molecule -> MetFrag-lite within same-formula groups
                    _fr = dict(zip(fsm, frag_rescore.score_molecule(SPEC_OF.get(str(mid), []), fsm, cache=FRAG_CACHE)))
                    o = gl_fuse.rerank_multi(fsm, fk, fsc, [_form2(x) for x in fsm], [_fr], [CFG['FRAG_GAP_LAM']], top_n=len(fsm))
                    n48['frag'] += int(o[:25] != list(range(min(25, len(o)))))
                    fsm, fk, fsc = _take(o, fsm, fk, fsc)
                except Exception as ex:
                    print('frag gap rerank failed', mid, repr(ex))
            _gx = gl_of(mid)
            if CFG['FRAG_ALL_LAM'] > 0 and len(fsm) > 1 and _gx:
                try:                     # v54: MetFrag-lite next to GLACIER inside same-formula groups (joint z-sum)
                    _fr = dict(zip(fsm, frag_rescore.score_molecule(SPEC_OF.get(str(mid), []), fsm, cache=FRAG_CACHE)))
                    o = gl_fuse.rerank_multi(fsm, fk, fsc, [_form2(x) for x in fsm], [_gx, _fr], [GL_LAM, CFG['FRAG_ALL_LAM']], top_n=len(fsm))
                    n48['frag_all'] += int(o[:25] != list(range(min(25, len(o)))))
                    fsm, fk, fsc = _take(o, fsm, fk, fsc)
                except Exception as ex:
                    print('frag all rerank failed', mid, repr(ex))
            if CFG['GL_XFORM_LAM'] > 0 and len(fsm) > 1 and _gx:
                try:                     # v54: cross-formula GLACIER over the whole list, on top of the current order
                    _gv = []
                    for s_, k_ in zip(fsm, fk):
                        v_ = _gx.get(s_)
                        if v_ is None and k_ is not None:
                            v_ = _gx.get(k_)
                        try:
                            v_ = float(v_)
                        except (TypeError, ValueError):
                            v_ = float('nan')
                        _gv.append(v_ if np.isfinite(v_) else float('nan'))
                    _gv = np.asarray(_gv, np.float64); _ok = np.isfinite(_gv)
                    if _ok.sum() >= 2 and np.std(_gv[_ok]) > 1e-12:
                        _pos = 1.0 / (KRR + np.arange(1, len(fsm) + 1, dtype=np.float64))
                        _zp = (_pos - _pos.mean()) / (_pos.std() + 1e-12)
                        _zg = np.where(_ok, (_gv - _gv[_ok].mean()) / (_gv[_ok].std() + 1e-12), 0.0)
                        o = list(np.argsort(-(_zp + CFG['GL_XFORM_LAM'] * _zg), kind='stable'))
                        n48['xform'] += int(o[:25] != list(range(min(25, len(o)))))
                        fsm, fk, fsc = _take(o, fsm, fk, fsc)
                except Exception as ex:
                    print('cross-formula GLACIER failed', mid, repr(ex))
            if CFG['DIVERSIFY'] and len(fsm) > 7 and gl_of(mid):
                try:
                    _f0 = list(fsm)
                    fsm, fk = _diversify(fsm, fk, [_form2(x) for x in fsm], gl_of(mid), start=7, cap=5, zgap=0.5)
                    n48['diversified'] += int(fsm != _f0)
                except Exception as ex:
                    print('diversify failed', mid, repr(ex))
            if shield is not None and fsm and fsm[0] != shield:
                fsm = [shield] + [x for x in fsm if x != shield]
                n48[shield_kind] += 1
            changed += int(bool(vs) and fsm[:1] != vs[:1])
            FUSION_OVERFLOW[str(mid)] = list(fsm[25:])
            vs = fsm[:25]
            if CFG['BACKFILL'] and len(vs) < 25:          # v48: fill short lists from engine 2 (key-deduplicated)
                seen = {chem.score_key(x) or x for x in vs}; _n0 = len(vs)
                for c_ in e['smiles']:
                    ck = chem.score_key(c_) or c_
                    if ck not in seen:
                        seen.add(ck); vs.append(c_)
                    if len(vs) >= 25:
                        break
                n48['backfilled'] += int(len(vs) > _n0)
        out.append((mid, ';'.join(vs[:25]) if vs else 'CCO'))
    fs = pd.DataFrame(out, columns=['molecule_id', 'smiles'])
    assert len(fs) == len(v4) and fs.molecule_id.is_unique and fs.smiles.notna().all()
    assert fs.smiles.map(lambda s: len(s.split(';'))).max() <= 25
    fs.to_csv('submission.csv', index=False)
    print('fused (+ICE) submission written; top-1 changed in', changed, '| ICE reordered', n_ice, f'{time.time()-T0:.0f}s')
    print('v48 final-list stats', n48, '| SHIELD_LIB', CFG['SHIELD_LIB'], 'SHIELD_CONS', CFG['SHIELD_CONS'],
          'ALPHA_LOW', CFG['ALPHA_LOW'], 'DIVERSIFY', CFG['DIVERSIFY'], 'BACKFILL', CFG['BACKFILL'])


# ===== part 17 of 22 =====
# v32: the clean pool channel as a third reciprocal-rank vote on the final list (POOLCH_BETA > 0),
# or as the whole submission (FINAL_SOURCE == 'poolch', a probe). Default: no change.
if (CFG['FINAL_SOURCE'] == 'poolch' or CFG['POOLCH_BETA'] > 0) and POOLCH:
    _sub = pd.read_csv('submission.csv')
    _rows, _n_top = [], 0
    for mid, s in zip(_sub.molecule_id, _sub.smiles):
        cur = [x for x in s.split(';') if x and x != 'CCO']
        pch = POOLCH.get(str(mid))
        if not pch:
            new = cur
        elif CFG['FINAL_SOURCE'] == 'poolch':
            new = list(pch['smiles'][:25])
        else:
            sc, smi_of = {}, {}
            for r, x in enumerate(cur, 1):
                k = chem.score_key(x) or x
                sc[k] = sc.get(k, 0.0) + 1.0 / (KRR + r); smi_of.setdefault(k, x)
            for r, x in enumerate(pch['smiles'], 1):
                k = chem.score_key(x) or x
                sc[k] = sc.get(k, 0.0) + CFG['POOLCH_BETA'] / (KRR + r); smi_of.setdefault(k, x)
            new = [smi_of[k] for k in sorted(sc, key=lambda k: -sc[k])[:25]]
        _n_top += int(new[:1] != cur[:1])
        _rows.append((mid, ';'.join(new[:25]) if new else 'CCO'))
    _sub = pd.DataFrame(_rows, columns=['molecule_id', 'smiles'])
    assert _sub.molecule_id.is_unique and _sub.smiles.notna().all()
    assert _sub.smiles.map(lambda s: len(s.split(';'))).max() <= 25
    _sub.to_csv('submission.csv', index=False)
    print('v32 pool channel applied: source', CFG['FINAL_SOURCE'], 'beta', CFG['POOLCH_BETA'], '| top-1 changed', _n_top)


# ===== part 18 of 22 =====
# v33: training-library candidates whose own reference spectra do not match the query (library max-sim < TAU)
# are almost never the answer (enveda-np-examples: 1.2% of true class-1 molecules fall below 0.4). Move them behind
# the other candidates, keeping both groups in their current order.
if CFG['TRAIN_GATE_TAU'] > 0:
    _sub = pd.read_csv('submission.csv')
    _rows, _n_changed, _n_top = [], 0, 0
    for mid, s in zip(_sub.molecule_id, _sub.smiles):
        cur = [x for x in s.split(';') if x and x != 'CCO']
        ls = LIBSIM.get(mid, {})
        ok, bad = [], []
        for x in cur:
            k = chem.score_key(x)
            (bad if (k in ls and ls[k] < CFG['TRAIN_GATE_TAU']) else ok).append(x)
        new = ok + bad
        _n_changed += int(new != cur); _n_top += int(new[:1] != cur[:1])
        _rows.append((mid, ';'.join(new[:25]) if new else 'CCO'))
    _sub = pd.DataFrame(_rows, columns=['molecule_id', 'smiles'])
    assert _sub.molecule_id.is_unique and _sub.smiles.notna().all()
    _sub.to_csv('submission.csv', index=False)
    print('v33 train gate tau', CFG['TRAIN_GATE_TAU'], '| lists changed', _n_changed, '| top-1 changed', _n_top)


# ===== part 19 of 22 =====
# v31 probe: keep one candidate type only (FINAL_FILTER); 'none' leaves submission.csv untouched
if CFG['FINAL_FILTER'] != 'none':
    _pm = pd.read_parquet(os.path.join(POOL_DIR, 'pool_meta.parquet'), columns=['key', 'train_sid'])
    _is_train = dict(zip(_pm.key.values, _pm.train_sid.values >= 0))
    _pc_keys = {m: set(p.get('pc_keys', [])) for m, p in (PC.items() if isinstance(PC, dict) else [])}
    def _ctype(mid, k):
        if k in GEN_KEYS.get(mid, set()):
            return 'gen'
        if k in _is_train:
            return 'train' if _is_train[k] else 'coconut'
        if k in _pc_keys.get(mid, set()):
            return 'pubchem'
        return 'other'
    _sub = pd.read_csv('submission.csv')
    _rows, _cnt = [], {}
    for mid, s in zip(_sub.molecule_id, _sub.smiles):
        keep = []
        for x in s.split(';'):
            k = chem.score_key(x) if x and x != 'CCO' else None
            t = _ctype(mid, k) if k else 'none'
            _cnt[t] = _cnt.get(t, 0) + 1
            if t == CFG['FINAL_FILTER']:
                keep.append(x)
        _rows.append((mid, ';'.join(keep[:25]) if keep else 'CCO'))
    _sub = pd.DataFrame(_rows, columns=['molecule_id', 'smiles'])
    assert _sub.molecule_id.is_unique and _sub.smiles.notna().all()
    _sub.to_csv('submission.csv', index=False)
    print('FINAL_FILTER', CFG['FINAL_FILTER'], '| candidate types in the unfiltered lists:', _cnt,
          '| molecules with a non-empty list:', int((_sub.smiles != 'CCO').sum()))


# ===== part 20 of 22 =====
# v45: final list clean-up (public v44 idea): drop unparsable SMILES and later duplicates of the same score key,
# keep the order, never return an empty list. FINAL_CLEAN = 0 leaves submission.csv untouched.
if CFG['FINAL_CLEAN']:
    from rdkit import Chem as _VC
    _sub = pd.read_csv('submission.csv')
    _rows, _n_bad, _n_dup = [], 0, 0
    for mid, s in zip(_sub.molecule_id, _sub.smiles):
        out, seen = [], set()
        for x in str(s).split(';'):
            x = x.strip()
            if not x:
                continue
            k = chem.score_key(x) if _VC.MolFromSmiles(x) is not None else None
            if k is None:
                _n_bad += 1
                continue
            if k in seen:
                _n_dup += 1
                continue
            seen.add(k); out.append(x)
            if len(out) == 25:
                break
        _rows.append((mid, ';'.join(out) if out else 'CCO'))
    _sub = pd.DataFrame(_rows, columns=['molecule_id', 'smiles'])
    assert _sub.molecule_id.is_unique and _sub.smiles.notna().all()
    assert _sub.smiles.str.split(';').map(len).between(1, 25).all()
    _sub.to_csv('submission.csv', index=False)
    print('FINAL_CLEAN: dropped unparsable', _n_bad, '| duplicate keys', _n_dup)


# ===== part 21 of 22 =====
# v50 (public obstacledeveloper "V1.1 metric audit and safe tail" / flexonafft): final metric-safe pass. Keep the first
# occurrence of every OFFICIAL metric identity in order (later duplicates only waste ranks), then fill free slots up to
# 25 from the fused-list overflow (ranks 26-40), the base-list tail (26-TOPN), engine 2 and the PubChem list. No existing
# identity can move down (checked per molecule; a failed check keeps the old list). METRIC_TAIL = 0: no change.
if CFG['METRIC_TAIL']:
    def _safe_extend(original, extra, limit=25):
        out, seen = [], set()
        for smi in list(original) + list(extra):
            smi = str(smi).strip()
            ident = metric_identity(smi)
            if ident is not None and ident not in seen:
                seen.add(ident); out.append(smi)
                if len(out) == limit:
                    break
        return out
    def _first_ranks(smis):
        r = {}
        for i, s in enumerate(smis, 1):
            ident = metric_identity(s)
            if ident is not None:
                r.setdefault(ident, i)
        return r
    _sub = pd.read_csv('submission.csv')
    _rows, _st = [], dict(changed=0, dup_removed=0, invalid_removed=0, filled=0, check_failed=0)
    for _mid, _s in zip(_sub.molecule_id, _sub.smiles):
        _orig = [x.strip() for x in str(_s).split(';') if x.strip() and x.strip() != 'CCO']
        _b = BASE_TAIL.get(_mid, BASE_TAIL.get(str(_mid), []))
        _e = ENG.get(str(_mid), {}) if isinstance(ENG, dict) else {}
        _p = (PC.get(_mid) or PC.get(str(_mid)) or {}) if isinstance(PC, dict) else {}
        _extra = list(FUSION_OVERFLOW.get(str(_mid), [])) + list(_b) + list(_e.get('smiles', []) or []) + list(_p.get('pc', []) or [])
        try:
            _clean = _safe_extend(_orig, [])
            _rev = _safe_extend(_clean, _extra)
            _old, _new = _first_ranks(_orig), _first_ranks(_rev)
            if not all(k in _new and _new[k] <= r for k, r in _old.items()):
                raise AssertionError('an identity moved down')
            _st['invalid_removed'] += sum(metric_identity(x) is None for x in _orig)
            _st['dup_removed'] += sum(metric_identity(x) is not None for x in _orig) - len(_old)
            _st['filled'] += len(_rev) - len(_clean)
        except Exception as _ex:
            if not IS_RERUN:
                raise
            print('metric tail failed -> list kept', _mid, repr(_ex)); _st['check_failed'] += 1
            _rev = _orig
        if not _rev:
            _rev = _orig or ['CCO']
        _st['changed'] += int(_rev != _orig)
        _rows.append((_mid, ';'.join(_rev[:25])))
    _fs = pd.DataFrame(_rows, columns=['molecule_id', 'smiles'])
    assert len(_fs) == len(_sub) and _fs.molecule_id.is_unique and _fs.smiles.notna().all()
    assert _fs.smiles.map(lambda s: len(s.split(';'))).max() <= 25
    _fs.to_csv('submission.csv', index=False)
    print('v50 metric tail:', _st)


# ===== part 22 of 22 =====
# v30: keep the notebook output small (the output listing API is rate limited); keep submission.csv + run_manifest.json
import shutil
for _d in ['ice_site', 'ice_work', 'gl_work', 'eng', 'work', 'smoke_comp', 'numba_cache', '__pycache__']:
    shutil.rmtree(os.path.join('/kaggle/working', _d), ignore_errors=True)
for _f in ['probe_core2.py', 'pc_runner.py', 'pc_lists.json', 'eng_lists.json', 'pool_runner.py', 'pool_lists.json']:
    try:
        os.remove(os.path.join('/kaggle/working', _f))
    except OSError:
        pass
print('working dir after cleanup:', sorted(os.listdir('/kaggle/working')))

