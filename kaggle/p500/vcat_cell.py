# ===== Vendor NP catalogs: mass-constrained structure candidates from public natural-product screening libraries =====
# The 25-slot list is dominated by candidates the pipeline already reaches (train spectra, COCONUT, the virtual tier).
# Public screening-library SDFs (AnalytiCon MEGx / NATx / MACROx, Selleck natural products) hold structures that are NOT
# in that pool: 12,581 of the 45,198 catalog structures are absent from the pool of the public v4 pipeline (train +
# COCONUT). A compound that was purchased and measured is exactly the kind of molecule that has no public reference
# spectra, so a catalog hit is evidence the pool cannot give.
# Modes (one file, one flag):
#   tail    - insert catalog structures that agree with the molecule's precursor-derived neutral mass (adduct-aware,
#             10 ppm) after rank 1, up to _VC_N_INSERT of them. Rank 1 is never touched; no existing candidate is
#             dropped before rank 25, so the only cost is the tail ordering.
#   novel   - same, but only structures absent from the pipeline pool (in_pool == 0): pure new information.
#   wide    - same, but fill the whole list (up to 24 catalog candidates): maximum tail coverage.
#   promote - rank-1 takeover, strict guard: exactly ONE catalog structure in the mass window, absent from the
#             incumbent list (so the pipeline cannot propose it) and absent from the pool. Measured cost/benefit on
#             269,846 train molecules (analysis/vcat/train_precision.py): a unique mass-matched candidate is 99.4 %
#             the true structure when the truth is in the catalog, but the same guard also fires on 13.3 % of
#             molecules whose truth is not in the catalog, where it is 100 % wrong. So this mode is a bet on the
#             catalog-derived fraction of the hidden test: it pays only above ~47 %.
#   class3  - rank-1 takeover from the catalog-only subset (in_pc == 0, in_pool == 0: 670 structures that neither
#             PubChem nor the pipeline pool contains), same unique-window guard. False-alarm rate on the 269,846
#             train molecules is 2.99 % (analysis/vcat/false_alarm.py) instead of 13.3 %, so it pays once ~3.5 % of
#             the hidden test is drawn from that subset.
# Fails closed: any error keeps the original file.
_VC_ON = True
_VC_MODE = 'tail'
_VC_PPM = 10.0
_VC_N_INSERT = 8
_VC_CAP_S = 900.0
_VC_VERSION = "2.1.0"
# MEASURED (rank-profile probes 58143973 / 58144575 / 58155287): with the full 25-list scoring 0.478, the
# top-1-only list scored 0.440 and the top-5-only list 0.477. So ranks 2-5 carry ~0.037 and ranks 6-25 carry
# ~0.001. Insertions must therefore go in AFTER rank 5: the paying region is left untouched and the 20 dead
# slots absorb everything. v1/v2 spliced at rank 1, which pushed the real ranks 2-5 down for free.
_VC_SPLICE_AT = 5

_VC_SHIFT = {
    '[M+H]+': 1.007276466,
    '[M+NH4]+': 18.03382555,
    '[M-H2O+H]+': 1.007276466 - 18.01056468,
    '[M-2H2O+H]+': 1.007276466 - 2 * 18.01056468,
    '[M+Na]+': 22.989218,
    '[M+K]+': 38.963158,
    '[M-H]-': -1.007276466,
    '[M-H2O-H]-': -1.007276466 - 18.01056468,
    '[M+CH2O2-H]-': -1.007276466 + 46.00547934,
    '[M+Cl]-': 34.969402,
}


def vc_load(inp):
    """The catalog parquet (ik14, smiles, formula, mass, cat, prio, in_train, in_pool, in_pc) from the dataset."""
    import glob
    import os
    import pandas as pd
    hits = sorted(glob.glob(os.path.join(str(inp), '**', 'vendor_catalog.parquet'), recursive=True), key=len)
    if not hits:
        raise FileNotFoundError('vendor_catalog.parquet')
    df = pd.read_parquet(hits[0])
    keep = ['ik14', 'smiles', 'mass', 'cat', 'prio', 'in_train', 'in_pool']
    if 'in_pc' in df.columns:
        keep.append('in_pc')
    df = df[keep]
    for c in ('mass', 'prio', 'in_train', 'in_pool', 'in_pc'):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.dropna(subset=['mass', 'smiles']).sort_values('mass', kind='mergesort').reset_index(drop=True)
    print(f'[vcat] catalog {hits[0]} rows {len(df)} cats {sorted(df.cat.unique())}', flush=True)
    return df


def vc_plan(cat, test, ppm=None, subset=None):
    """molecule_id -> ranked [(smiles, votes, in_train, in_pool, prio, err_da)] from the adduct-aware neutral mass."""
    import numpy as np
    ppm = _VC_PPM if ppm is None else float(ppm)
    if subset == 'catalog:3':
        cat = cat[(cat['in_pc'] == 0) & (cat['in_pool'] == 0)]
        print(f'[vcat] subset catalog:3 -> {len(cat)} structures absent from PubChem AND from the pipeline pool', flush=True)
    mass = cat['mass'].to_numpy(dtype='float64')
    smi = cat['smiles'].astype(str).to_numpy()
    ik14 = cat['ik14'].astype(str).to_numpy()
    prio = cat['prio'].to_numpy(dtype='int32')
    itr = cat['in_train'].to_numpy(dtype='int32')
    ipo = cat['in_pool'].to_numpy(dtype='int32')
    votes, best = {}, {}
    for mid, ad, pm in zip(test['molecule_id'].astype(str), test['adduct'].astype(str),
                           test['precursor_mz'].astype(float)):
        shift = _VC_SHIFT.get(ad.strip())
        if shift is None or not np.isfinite(pm):
            continue
        neutral = float(pm) - shift
        tol = max(neutral, 1.0) * ppm * 1e-6
        a = int(np.searchsorted(mass, neutral - tol, 'left'))
        b = int(np.searchsorted(mass, neutral + tol, 'right'))
        if b <= a:
            continue
        mol = votes.setdefault(mid, {})
        for j in range(a, b):
            err = abs(mass[j] - neutral)
            k = ik14[j]
            cur = mol.get(k)
            mol[k] = [1, err, j] if cur is None else [cur[0] + 1, min(cur[1], err), j]
    plan = {}
    for mid, mol in votes.items():
        ranked = sorted(mol.items(), key=lambda kv: (-kv[1][0], itr[kv[1][2]], ipo[kv[1][2]], prio[kv[1][2]], kv[1][1]))
        plan[mid] = [(smi[j], v[0], int(itr[j]), int(ipo[j]), int(prio[j]), float(v[1])) for k, v in ranked for j in (v[2],)]
    return plan


def vc_apply(lists, plan, n_insert=None, mode=None):
    """Insert catalog candidates after _VC_SPLICE_AT; ranks 1..5 are never touched and no existing candidate is
    dropped before the 25-slot cap forces it."""
    mode = _VC_MODE if mode is None else str(mode)
    n_insert = _VC_N_INSERT if n_insert is None else int(n_insert)
    if mode == 'wide':
        n_insert = 24
    if mode in ('promote', 'class3'):
        return vc_promote(lists, plan)
    out, stats = {}, dict(molecules=len(lists), mode=mode, with_plan=0, inserted=0, changed=0, moved_rank2=0,
                          moved_rank5=0, inserted_not_train=0, inserted_not_pool=0, max_rank=0)
    for mid, cands in lists.items():
        cur = list(cands)
        ranked = plan.get(mid) or []
        if not ranked:
            out[mid] = cur
            continue
        stats['with_plan'] += 1
        seen = set(cur)
        add, meta = [], []
        for row in ranked:
            s = row[0]
            if not s or s in seen:
                continue
            if ';' in s:
                continue
            if mode == 'novel' and row[3] != 0:
                continue
            seen.add(s)
            add.append(s)
            meta.append(row)
            if len(add) >= n_insert:
                break
        if not add:
            out[mid] = cur
            continue
        k = min(_VC_SPLICE_AT, len(cur))
        new = (cur[:k] + add + cur[k:])[:25]
        if len(new) < 25 and len(cur) >= 25:          # never lose slots: the tail is what pays for the insertion
            new = (new + cur[len(new):])[:25]
        stats['inserted'] += len(add)
        stats['inserted_not_train'] += sum(1 for r in meta if r[2] == 0)
        stats['inserted_not_pool'] += sum(1 for r in meta if r[3] == 0)
        stats['changed'] += int(new != cur)
        stats['moved_rank2'] += int(len(new) > 1 and len(cur) > 1 and new[1] != cur[1])
        stats['moved_rank5'] += int(new[:k] != cur[:k])
        out[mid] = new
    for v in out.values():
        stats['max_rank'] = max(stats['max_rank'], len(v))
    return out, stats


def vc_promote(lists, plan):
    """Rank-1 takeover with the strict guard: one catalog structure in the window, not in the list, not in the pool."""
    out, stats = {}, dict(molecules=len(lists), mode=_VC_MODE, with_plan=0, fired=0, changed=0,
                          skipped_ambiguity=0, skipped_already=0, skipped_pool=0, max_rank=0)
    for mid, cands in lists.items():
        cur = list(cands)
        ranked = plan.get(mid) or []
        if not ranked:
            out[mid] = cur
            continue
        stats['with_plan'] += 1
        if len(ranked) > 1:
            stats['skipped_ambiguity'] += 1
            out[mid] = cur
            continue
        s, votes, in_train, in_pool, prio, err = ranked[0]
        if not s or ';' in s or s in cur:
            stats['skipped_already'] += 1
            out[mid] = cur
            continue
        if in_pool != 0:
            stats['skipped_pool'] += 1
            out[mid] = cur
            continue
        stats['fired'] += 1
        new = ([s] + cur)[:25]
        stats['changed'] += int(new != cur)
        out[mid] = new
    for v in out.values():
        stats['max_rank'] = max(stats['max_rank'], len(v))
    return out, stats


def vc_run(work, inp, is_rerun, enabled=True, cap_s=_VC_CAP_S):
    import csv
    import io
    import json
    import os
    import time
    from pathlib import Path
    started = time.monotonic()
    audit = dict(version=_VC_VERSION, status='started', mode=_VC_MODE, ppm=_VC_PPM, n_insert=_VC_N_INSERT,
                 is_rerun=bool(is_rerun))
    target = Path(work) / 'submission.csv'
    try:
        if not enabled:
            audit['status'] = 'disabled'
            return audit
        before = target.read_bytes()
        rows = list(csv.reader(io.StringIO(before.decode('utf-8'), newline='')))
        if not rows or rows[0] != ['molecule_id', 'smiles']:
            raise ValueError('invalid submission header')
        lists = {r[0]: [t for t in r[1].split(';') if t][:25] for r in rows[1:]}
        import pandas as pd
        test_files = sorted(Path(inp).rglob('test.parquet'), key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))))
        test = pd.read_parquet(test_files[0], columns=['molecule_id', 'adduct', 'precursor_mz'])
        cat = vc_load(inp)
        audit['catalog_rows'] = int(len(cat))
        plan = vc_plan(cat, test, subset='catalog:3' if _VC_MODE == 'class3' else None)
        audit['plan_molecules'] = len(plan)
        if _VC_MODE == 'class3':
            audit['subset_rows'] = int(((cat['in_pc'] == 0) & (cat['in_pool'] == 0)).sum())
        if time.monotonic() > started + float(cap_s):
            raise TimeoutError('vcat time budget exhausted')
        out, stats = vc_apply(lists, plan)
        audit.update(stats)
        if stats['changed']:
            stream = io.StringIO(newline='')
            writer = csv.writer(stream, lineterminator='\n')
            writer.writerow(['molecule_id', 'smiles'])
            writer.writerows((m, ';'.join(out[m])) for m in lists)
            after = stream.getvalue().encode('utf-8')
            check = {r[0]: [t for t in r[1].split(';') if t] for r in list(csv.reader(io.StringIO(after.decode('utf-8'), newline='')))[1:]}
            if list(check) != list(lists) or any(len(check[m]) > 25 or not check[m] for m in lists):
                raise ValueError('list-shape check failed')
            if target.read_bytes() != before:
                raise RuntimeError('submission changed concurrently')
            (Path(work) / 'submission_pre_vcat.csv').write_bytes(before)
            tmp = target.with_name('submission.csv.vcat_tmp')
            tmp.write_bytes(after)
            os.replace(tmp, target)
        audit['status'] = 'applied'
    except Exception as error:
        audit.update(status='failed closed: original bytes kept', exception=repr(error)[:500])
    audit['elapsed_s'] = round(time.monotonic() - started, 1)
    try:
        (Path(work) / 'vcat_audit.json').write_text(json.dumps(audit, indent=1, default=str) + '\n')
    except Exception:
        pass
    print('[vcat]', json.dumps(audit, default=str), flush=True)
    return audit


# self-checks: adduct table, splice position, insertion rule, promotion guard
assert len(_VC_SHIFT) == 10 and abs(_VC_SHIFT['[M+Na]+'] - 22.989218) < 1e-6
_VC_25 = ['r%d' % i for i in range(1, 26)]                     # a realistic 25-slot list
_vc_plan_demo = {'m1': [('CC', 3, 0, 0, 0, 0.001), ('CCC', 3, 1, 1, 0, 0.001), ('CCO', 1, 0, 1, 2, 0.002)]}
_vc_out, _vc_st = vc_apply({'m1': _VC_25}, _vc_plan_demo, n_insert=2, mode='tail')
assert _vc_out['m1'][:5] == _VC_25[:5], _vc_out['m1'][:6]          # ranks 1-5 untouched: the paying region
assert _vc_out['m1'][5:7] == ['CC', 'CCC'], _vc_out['m1'][:8]      # new candidates land at 6,7
assert _vc_out['m1'][7] == 'r6' and len(_vc_out['m1']) == 25, _vc_out['m1'][6:9]
assert _vc_st['inserted'] == 2 and _vc_st['moved_rank2'] == 0 and _vc_st['moved_rank5'] == 0
assert _vc_st['inserted_not_train'] == 1
_vc_out2, _vc_st2 = vc_apply({'m2': ['a', 'b']}, {}, n_insert=2, mode='tail')
assert _vc_out2['m2'] == ['a', 'b'] and _vc_st2['inserted'] == 0
_vc_out3, _ = vc_apply({'m3': _VC_25}, {'m3': _vc_plan_demo['m1']}, n_insert=5, mode='tail')
assert _vc_out3['m3'][5] == 'CC' and len(_vc_out3['m3']) == 25, _vc_out3['m3'][:7]
_vc_dup = ['x', 'CC'] + ['r%d' % i for i in range(2, 25)]
_vc_out3b, _ = vc_apply({'m3b': _vc_dup}, {'m3b': _vc_plan_demo['m1']}, n_insert=5, mode='tail')
assert _vc_out3b['m3b'][5] == 'CCC' and _vc_out3b['m3b'][:5] == _vc_dup[:5], _vc_out3b['m3b'][:8]
assert len(_vc_out3b['m3b']) == len(set(_vc_out3b['m3b'])) == 25
_vc_plan_demo2 = {'m4': [('X%d' % i, 1, 0, 0, 0, 0.0) for i in range(40)]}
_vc_out4, _ = vc_apply({'m4': _VC_25}, _vc_plan_demo2, n_insert=8, mode='tail')
assert len(_vc_out4['m4']) == 25 and _vc_out4['m4'][:5] == _VC_25[:5]
assert _vc_out4['m4'][5] == 'X0' and _vc_out4['m4'][12] == 'X7'
_vc_out5, _vc_st5 = vc_apply({'m5': _VC_25}, {'m5': _vc_plan_demo['m1']}, mode='novel')   # only the in_pool == 0 row
assert _vc_out5['m5'][5] == 'CC' and 'CCO' not in _vc_out5['m5'], _vc_out5['m5'][:8]
assert _vc_st5['inserted'] == 1 and _vc_st5['inserted_not_pool'] == 1
_vc_out6, _vc_st6 = vc_apply({'m6': _VC_25}, {'m6': _vc_plan_demo2['m4']}, mode='wide')
assert len(_vc_out6['m6']) == 25 and _vc_out6['m6'][:5] == _VC_25[:5], _vc_out6['m6'][:7]
assert _vc_out6['m6'][5] == 'X0' and _vc_out6['m6'][24] == 'X19', _vc_out6['m6'][-2:]
assert _vc_st6['moved_rank5'] == 0 and _vc_st6['moved_rank2'] == 0
_vc_p1, _vc_s1 = vc_promote({'m7': ['pipe1', 'pipe2']}, {'m7': [('ONLY', 2, 0, 0, 0, 0.001)]})
assert _vc_p1['m7'] == ['ONLY', 'pipe1', 'pipe2'] and _vc_s1['fired'] == 1 and _vc_s1['changed'] == 1
_vc_p2, _vc_s2 = vc_promote({'m8': ['pipe1']}, {'m8': [('ONLY', 2, 0, 1, 0, 0.001)]})        # in the pool: pipeline had it
assert _vc_p2['m8'] == ['pipe1'] and _vc_s2['skipped_pool'] == 1
_vc_p3, _vc_s3 = vc_promote({'m9': ['pipe1']}, {'m9': _vc_plan_demo['m1']})                    # ambiguous window
assert _vc_p3['m9'] == ['pipe1'] and _vc_s3['skipped_ambiguity'] == 1

_VC_NOTEBOOK = __name__ == '__main__'
if _VC_NOTEBOOK and _VC_ON:
    import json as _vc_json
    import os as _vc_os
    import time as _vc_t
    _vc_rerun = bool(_vc_os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    _vc_root = str(globals().get('ROOT', '/kaggle/working'))
    _vc_left = 8.7 * 3600 - (_vc_t.time() - float(globals().get('NB_T0', _vc_t.time())))
    try:
        if _vc_rerun and not bool(globals().get('PIPELINE_DONE')):
            _vc_audit = dict(status='pipeline not done: original bytes kept', is_rerun=True)
        elif _vc_left < 120:
            _vc_audit = dict(status='session time guard: original bytes kept', left_s=round(_vc_left),
                             is_rerun=_vc_rerun)
        else:
            _vc_audit = vc_run(work=_vc_root, inp=str(globals().get('INPUT', '/kaggle/input')), is_rerun=_vc_rerun,
                               enabled=_VC_ON, cap_s=min(_VC_CAP_S, max(60.0, _vc_left - 120)))
            _vc_audit['left_s'] = round(_vc_left)
    except Exception as _vc_e:
        # fail closed in every mode: an exception here must never take the submission down with it, and it must
        # never leave the notebook looking successful (v2.0.0 re-raised on the commit path, which turned a
        # recoverable cell error into a failed kernel).
        _vc_audit = dict(status='failed closed: original bytes kept', exception=repr(_vc_e)[:500],
                         is_rerun=_vc_rerun)
        try:
            _vc_json.dump(_vc_audit, open(_vc_os.path.join(_vc_root, 'vcat_audit.json'), 'w'), indent=1, default=str)
        except Exception:
            pass
    print('[vcat]', _vc_json.dumps(_vc_audit, default=str), flush=True)
