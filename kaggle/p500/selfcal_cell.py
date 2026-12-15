# ===== ours: SELFCAL - hidden-set self-calibration of the VT rank-1 margin (runs LAST, after VT and graft) =====
# Molecules with a confident library hit (pipeline library_max >= 0.9) have an effectively known answer K = their rank 1
# before VT. The VT merge never looks at library evidence, so re-running vt_core.merge (submission_before_vt.csv +
# vt_lists.json, both written by the VT cell) on those molecules under a menu of rank-1 margins c1 shows how often each
# margin pushes a known answer off rank 1. VT candidates are never pool structures, so on this dev set a setting can only
# LOSE: the check is one-sided (a harm guard), it cannot see VT's gains. The best setting is applied to the VT-stratum
# molecules WITHOUT a library hit (library_max < 0.825) only if it beats the current c1 by >= 2 molecules (sum of 1/rank
# of K); otherwise nothing changes. Molecules a later cell (graft) changed after VT are never touched.
# Fails closed in the scoring rerun (any error keeps submission.csv bytes); in the commit run errors raise, and without
# the evidence file (commit runs have none) it runs dry on the dummy lists and writes selfcal_dry.csv only.
import os, sys, json, glob, time, traceback
import pandas as pd

_SC_ON = True
_SC_LIB = 0.9            # dev set: library_max >= this
_SC_NONLIB = 0.825       # apply set: library_max < this (the VT stratum's own library gate)
_SC_MIN_GAIN = 2.0       # molecules (sum of reciprocal-rank gains of K on the dev set)
_SC_MIN_DEV = 20         # fewer dev molecules than this: no decision
_SC_C1 = [1.25, 1.75, 2.0, 2.5, 3.0, 1e9]   # 1e9 = VT never takes rank 1 (ranks 2-25 unchanged)


def _sc_read(path):
    f = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert list(f.columns) == ['molecule_id', 'smiles'], (path, list(f.columns))
    return f


def _sc_ok(lst):
    return 1 <= len(lst) <= 25 and len(set(lst)) == len(lst) and all(isinstance(t, str) and t and ';' not in t for t in lst)


def _sc_rr(lst, k):
    return 1.0 / (lst.index(k) + 1) if k in lst[:25] else 0.0


def sc_run(work='/kaggle/working', test=None, is_rerun=False, rule=None, min_gain=_SC_MIN_GAIN, min_dev=_SC_MIN_DEV):
    t0 = time.time(); audit = {'status': 'start'}
    sub_path = os.path.join(work, 'submission.csv')
    sys.path.insert(0, os.path.join(work, 'vt_channel'))
    import vt_core
    rule = dict(rule or {'mode': 'score', 'c': 1.0, 'c1': 1.5, 'pmin': 1, 'kmax': 10, 'strat': 'notrestpos', 'fill': [3, 8], 'cmp1': True})
    assert rule.get('mode') == 'score', rule
    sub, pre = _sc_read(sub_path), _sc_read(os.path.join(work, 'submission_before_vt.csv'))
    assert sub.molecule_id.tolist() == pre.molecule_id.tolist(), 'molecule order differs from submission_before_vt.csv'
    R = json.load(open(os.path.join(work, 'vt_lists.json'), encoding='utf8'))
    ev = os.path.join(work, 'frozen_candidate_evidence.parquet'); ext = os.path.join(work, 'submission_pre_apex_extlib.csv')
    dry = not os.path.isfile(ev)
    if dry:
        assert not is_rerun, 'frozen_candidate_evidence.parquet missing in the scoring rerun'
        lm, strat = {}, None                   # commit run: every molecule with a VT record is dev and apply set (plumbing only)
    else:
        lm = pd.read_parquet(ev, columns=['molecule_id', 'library_max']).groupby('molecule_id').library_max.max().to_dict()
        strat = None
        if rule.get('strat'):                  # the VT cell's stratum, recomputed exactly as it did (input = submission_before_vt)
            pr = dict(_sc_read(ext).values) if os.path.exists(ext) else {}
            te = pd.read_parquet(test, columns=['molecule_id', 'ionization_mode'])
            po = te.assign(p=te.ionization_mode.astype(str).str.lower().str.startswith('pos')).groupby('molecule_id').p.all().to_dict()
            same = (lambda a, b: a.split(';')[0] == b.split(';')[0]) if rule.get('cmp1') else (lambda a, b: a == b)
            pu = os.path.join(work, 'submission_pre_uniq.csv')
            cur = dict(_sc_read(pu).values) if (rule.get('cmp1') and os.path.exists(pu)) else {}
            strat = {str(m) for m, x in zip(pre.molecule_id, pre.smiles)
                     if not lm.get(m, 0.0) >= 0.825 and same(pr.get(m, x), cur.get(m, x)) and bool(po.get(m, False))}
            if rule['strat'] == 'notrestpos':
                strat = {str(m) for m in pre.molecule_id} - strat
    L = {str(m): [t for t in x.split(';') if t][:25] for m, x in zip(pre.molecule_id, pre.smiles)}
    S = {str(m): x.split(';') for m, x in zip(sub.molecule_id, sub.smiles)}
    dev, app, later = [], [], 0
    for m in L:
        d = R.get(m)
        if d is None or (strat is not None and m not in strat) or not L[m]:
            continue
        if vt_core.merge(L[m], d, rule) != S[m]:  # a later cell changed this list (or VT kept it on a merge failure)
            later += 1; continue
        if dry or lm.get(m, 0.0) >= _SC_LIB:
            dev.append(m)
        if dry or lm.get(m, 0.0) < _SC_NONLIB:
            app.append(m)
    menu = [('cur', rule)] + [(f'c1_{c:g}', dict(rule, c1=c)) for c in _SC_C1 if c != rule.get('c1', rule['c'])]
    res = {}
    for name, r in menu:
        lists = [vt_core.merge(L[m], R[m], r) for m in dev]
        assert all(_sc_ok(x) for x in lists), name
        rr = [_sc_rr(x, L[m][0]) for m, x in zip(dev, lists)]
        res[name] = {'c1': r.get('c1', r['c']), 'sum_rr': round(sum(rr), 3), 'k_off_rank1': sum(v < 1 for v in rr)}
    base = res['cur']['sum_rr']
    for v in res.values():
        v['gain'] = round(v['sum_rr'] - base, 3)
    best = max(res, key=lambda n: (res[n]['gain'], -abs(res[n]['c1'] - res['cur']['c1'])))   # ties: closest to the current c1
    go = best != 'cur' and res[best]['gain'] >= min_gain and len(dev) >= min_dev
    audit.update(mode='dry' if dry else 'live', rule=rule, n_mol=len(L), n_vt=len(R), n_dev=len(dev), n_apply_set=len(app),
                 later_changed=later, settings=res, best=best, decision='apply' if go else 'keep')
    out_path = os.path.join(work, 'selfcal_dry.csv') if dry else sub_path
    if go or dry:
        br = dict(menu)[best]; new = dict(S); changed = 0
        for m in app:
            x = vt_core.merge(L[m], R[m], br)
            assert _sc_ok(x), m
            changed += x != S[m]; new[m] = x
        frame = sub.copy(); frame['smiles'] = [';'.join(new[str(m)]) for m in sub.molecule_id]
        assert len(frame) == len(sub) and frame.molecule_id.tolist() == sub.molecule_id.tolist()
        assert all(_sc_ok(x.split(';')) for x in frame.smiles), 'bad list'
        if go and not dry:
            sub.to_csv(os.path.join(work, 'submission_before_selfcal.csv'), index=False)
        frame.to_csv(out_path + '.sc_tmp', index=False); os.replace(out_path + '.sc_tmp', out_path)
        audit.update(changed=changed, written=os.path.basename(out_path))
    audit.update(status='ok', elapsed_s=round(time.time() - t0, 1))
    return audit


def _sc_main():
    is_rerun = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    work = '/kaggle/working'; sub_path = os.path.join(work, 'submission.csv')
    keep = open(sub_path, 'rb').read() if os.path.isfile(sub_path) else None
    try:
        comp = str(globals()['COMP']) if 'COMP' in globals() else os.path.dirname(
            sorted(glob.glob('/kaggle/input/**/sample_submission.csv', recursive=True), key=len)[0])
        audit = sc_run(work, os.path.join(comp, 'test.parquet'), is_rerun, globals().get('VT_RULE'))
    except Exception as e:
        traceback.print_exc()
        audit = {'status': 'failed: submission.csv kept', 'error': repr(e)[:300]}
        if keep is not None and open(sub_path, 'rb').read() != keep:
            open(sub_path + '.sc_tmp', 'wb').write(keep); os.replace(sub_path + '.sc_tmp', sub_path)
        if not is_rerun:
            raise
    finally:
        try:
            json.dump(locals().get('audit', {'status': 'raised'}), open(os.path.join(work, 'selfcal_audit.json'), 'w'), indent=1, default=str)
        except Exception:
            pass
    print('[selfcal]', json.dumps(audit, default=str), flush=True)


_SC_NOTEBOOK = __name__ == '__main__'   # notebook cell; exec() in a local test passes another __name__
if _SC_NOTEBOOK and _SC_ON:
    _sc_main()
