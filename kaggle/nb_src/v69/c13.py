# all molecules -> base lists (v3.6 spectra construction and ordering)
te = pd.read_parquet(os.path.join(COMP, 'test.parquet'))
te['nm'] = chem.neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.values)
mols = list(te.groupby('molecule_id', sort=False))
BASE, n_err = {}, 0
ENG1_ROWS, ENG1_NAMES = [], None                   # v65 ENG1_DUMP
NEWRK_MODE, NEWRK_W = int(CFG['NEWRK_MODE']), float(CFG['NEWRK_W'])
newrk_stats = dict(molecules=0, top1_changed=0, failed=0)
if NEWRK_MODE:                                   # v67: second-stage engine-1 ranker (dataset casmi26-newranker)
    _nrk = json.load(open(find(CFG['NEWRK_FILE'])))
    NEWRK_FEATS = list(_nrk['features']); NEWRK_B = [lgb.Booster(model_str=_b) for _b in _nrk['boosters']]
    print('v67 new ranker:', CFG['NEWRK_FILE'], len(NEWRK_FEATS), 'features,', len(NEWRK_B), 'boosters | mode', NEWRK_MODE, '| w', NEWRK_W)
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
                if CFG['ENG1_DUMP']:               # v65: ranker inputs of the top-N candidates (one per key)
                    _XF = np.concatenate([X, F], 1); ENG1_NAMES = list(FEATURES) + list(names); _sk = set()
                    for _r, i in enumerate(order):
                        if C.key[i] in _sk:
                            continue
                        _sk.add(C.key[i])
                        ENG1_ROWS.append((str(mid), C.smiles[i], C.key[i], C.formula[i], int(C.pid[i]), float(score[i]),
                                          len(_sk), _XF[i].astype(np.float32)))
                        if len(_sk) >= CFG['ENG1_DUMP']:
                            break
                seen = set()
                _sel = []
                for i in order:
                    k = C.key[i]
                    if k in seen: continue
                    seen.add(k); smis.append(_out.get(int(i), C.smiles[i])); keys.append(k); scs.append(float(score[i])); forms.append(C.formula[i]); pids_.append(int(C.pid[i]))
                    _sel.append(int(i))
                    if len(smis) >= TOPN: break
                if NEWRK_MODE and len(_sel) > 1:  # v67: re-order the top-TOPN with the new ranker (1) or old + new z (2)
                    try:
                        _pos = {n_: j_ for j_, n_ in enumerate(list(FEATURES) + list(names))}
                        _XN = np.concatenate([X, F], 1)[_sel][:, [_pos[f_] for f_ in NEWRK_FEATS]].astype(np.float32)
                        _ns = np.mean([b_.predict(_XN, num_threads=4) for b_ in NEWRK_B], axis=0)
                        if NEWRK_MODE == 2:
                            _so = np.asarray(scs, np.float64)
                            _ns = (_so - _so.mean()) / (_so.std() + 1e-9) + NEWRK_W * (_ns - _ns.mean()) / (_ns.std() + 1e-9)
                        _o = np.argsort(-_ns, kind='stable')
                        smis = [smis[j_] for j_ in _o]; keys = [keys[j_] for j_ in _o]; forms = [forms[j_] for j_ in _o]
                        pids_ = [pids_[j_] for j_ in _o]; scs = [float(_ns[j_]) for j_ in _o]
                        newrk_stats['molecules'] += 1; newrk_stats['top1_changed'] += int(_o[0] != 0)
                    except Exception as _e:
                        newrk_stats['failed'] += 1
                        print('NEWRK failed', mid, repr(_e)[:200])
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
if CFG['ENG1_DUMP'] and ENG1_ROWS:                 # v65: one row per (molecule, candidate), feature columns f_<name>
    _E1 = pd.DataFrame([r[:7] for r in ENG1_ROWS], columns=['mid', 'smiles', 'key', 'formula', 'pid', 'old_score', 'old_rank'])
    _E1['pop'] = [float(POOL_POP[p_]) if p_ >= 0 else np.nan for p_ in _E1.pid]
    _E1 = pd.concat([_E1, pd.DataFrame(np.stack([r[7] for r in ENG1_ROWS]), columns=[f'f_{n_}' for n_ in ENG1_NAMES])], axis=1)
    _E1.to_parquet('/kaggle/working/eng1_rows.parquet', index=False)
    print('v65 ENG1_DUMP rows', len(_E1), '| molecules', _E1.mid.nunique(), '| features', len(ENG1_NAMES))
if NEWRK_MODE:
    print('v67 new ranker stats', newrk_stats)
print('errors', n_err, '| popularity re-ranked lists', n_pp, '| v48 adduct-reconciled targets', n_recon)
print('v49 PubChem join: injected rows', n_join, 'in', n_join_mol, 'molecules, failures', n_join_err,
      '| library_max != engine lib_max:', n_lm_diff)
assert IS_RERUN or CFG['PC_JOIN_N'] == 0 or n_err == 0, 'base-list errors with the PubChem join on: fix before submitting'