# ===== ditygr: UNIQPOST - re-run UNIQ on the FINAL lists (after the virtual tier) =====
# UNIQ (one structure, one molecule) ran before VT, so VT's rank-1 inserts were never checked against the other test
# molecules. This cell runs UNIQ's own stored code (_SRC_UNIQ, set by the build) once more on submission.csv, in a
# sub-folder so none of the first run's files (uniq_audit.json, submission_pre_uniq.csv - VT reads it -, uniq_fp_*) are
# overwritten. Scoring rerun: any failure keeps submission.csv byte for byte. Commit run: dry run on the visible lists
# (submission.csv untouched); any failure raises.
import os as _uqp_os, json as _uqp_json, time as _uqp_time, shutil as _uqp_sh
from pathlib import Path as _uqp_P


def _uqp_main(rerun):
    t0 = _uqp_time.time()
    work = _uqp_P(str(ROOT)); target = work / 'submission.csv'
    audit = dict(status='started', rerun=rerun, pipeline_done=bool(globals().get('PIPELINE_DONE')))
    ns = {'__name__': 'uniqpost'}   # fresh namespace: UNIQ's notebook block stays off, later cells cannot shadow its names
    exec(compile(globals()['_SRC_UNIQ'], '<uniqpost-UNIQ>', 'exec'), ns)
    before = target.read_bytes()
    lists = ns['_uniq_parse'](before)
    keys = ns['_uniq_keys'](lists)
    vt1 = set()
    if (work / 'submission_before_vt.csv').exists():
        pv = ns['_uniq_parse']((work / 'submission_before_vt.csv').read_bytes())
        vt1 = {m for m in lists if m in pv and pv[m][0] != lists[m][0]}
    claims = {}
    for m, k in keys.items():
        if k and k[0] is not None:
            claims.setdefault(k[0], []).append(m)
    dup = {k: v for k, v in claims.items() if len(v) > 1}
    audit.update(molecules=len(lists), rank1_changed_by_vt=len(vt1), dup_structures=len(dup),
                 dup_claimants=sum(map(len, dup.values())), dup_structures_with_vt_rank1=sum(any(m in vt1 for m in v) for v in dup.values()),
                 dup_claimants_vt_rank1=sum(m in vt1 for v in dup.values() for m in v))
    if rerun and not audit['pipeline_done']:
        audit['status'] = 'pipeline not done: original bytes kept'; return audit
    left = 8.7 * 3600 - (_uqp_time.time() - float(globals().get('NB_T0', _uqp_time.time())))
    if left < 300:
        audit['status'] = 'session time guard: original bytes kept'; return audit
    sub = work / 'uniqpost'; sub.mkdir(exist_ok=True)
    (sub / 'submission.csv').write_bytes(before)
    ua = ns['run'](work=str(sub), inp=str(INPUT), pipeline_done=True, enabled=True, cap_s=min(1800.0, left - 180))
    audit['uniq'] = ua
    after = (sub / 'submission.csv').read_bytes()
    (sub / 'submission.csv').unlink()              # only /kaggle/working/submission.csv may look like a submission
    if ua.get('status') != 'applied':
        raise RuntimeError('UNIQ re-run: ' + str(ua.get('status')) + ' ' + str(ua.get('exception', ''))[:300])
    assert ua.get('duplicate_structures') == len(dup), (ua.get('duplicate_structures'), len(dup))   # same duplicate count as ours
    new = ns['_uniq_parse'](after)
    assert list(new) == list(lists) and all(sorted(new[m]) == sorted(lists[m]) for m in lists), 'not a permutation'
    audit.update(changed_lists=sum(new[m] != lists[m] for m in lists), top1_changed=sum(new[m][0] != lists[m][0] for m in lists),
                 top1_changed_vt=sum(new[m][0] != lists[m][0] for m in vt1))
    if rerun and after != before:
        if target.read_bytes() != before:
            raise RuntimeError('submission changed concurrently')
        (work / 'submission_pre_uniqpost.csv').write_bytes(before)
        tmp = work / 'submission.csv.uniqpost_tmp'
        tmp.write_bytes(after); _uqp_os.replace(tmp, target)
        audit['status'] = 'applied'
    else:
        audit['status'] = 'applied' if rerun else 'commit dry run ok: submission.csv untouched'
    audit['elapsed_s'] = round(_uqp_time.time() - t0, 1)
    return audit


_uqp_rerun = bool(_uqp_os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
try:
    _uqp_audit = _uqp_main(_uqp_rerun)
except Exception as _uqp_e:
    _uqp_audit = dict(status='failed closed: original bytes kept', exception=repr(_uqp_e)[:500])
    if not _uqp_rerun:
        raise
finally:
    try:
        _uqp_P(str(ROOT), 'uniqpost_audit.json').write_text(_uqp_json.dumps(globals().get('_uqp_audit', {}), indent=1, default=str))
    except Exception:
        pass
_uqp_short = {k: v for k, v in _uqp_audit.items() if k != 'uniq'}
_uqp_short.update({'uniq_' + k: v for k, v in _uqp_audit.get('uniq', {}).items() if not k.endswith('_ids')})
print('[uniqpost]', _uqp_json.dumps(_uqp_short, default=str), flush=True)
