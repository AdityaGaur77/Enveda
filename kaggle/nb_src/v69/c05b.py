# v45: optional engine-2 pair-LambdaRank tail (public "V44 PairTail Locked Top1", LB 0.417 with partial ICEBERG).
# CFG['ENG_PAIR_W'] = 0 keeps the v29 engine exactly (the pair model is not even trained).
FIT_LAMBDA = '''def fit_lambda_rankers(rank_train_path, priors=(0.35, 0.55)):
    """v45 (public v44): groupwise LambdaRank on megayak's fp-pair simulation rows."""
    from lightgbm import LGBMRanker
    z = np.load(rank_train_path, allow_pickle=True)
    X, Y, S, G = z["X"], z["Y"], z["S"], z["G"]
    if __import__("os").environ.get("CASMI_ENG2_FAIR") == "1":   # v69: no rows of the np simulation molecules
        _k = z["Q"] != list(map(str, z["sets"])).index("np"); X, Y, S, G = X[_k], Y[_k], S[_k], G[_k]
        log(f"ENG2_FAIR: pair rows without np {int(_k.sum()):,}")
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
    if os.environ.get('CASMI_ENG2_FAIR') == '1':   # v69: megayak's FPNets with all 3,150 simulation structures held out
        fp_models = sorted(glob.glob('/kaggle/input/**/ours_fpnet_*.pt', recursive=True))
        assert len(fp_models) == 2, fp_models
        print('ENG2_FAIR fp models', fp_models, flush=True)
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
