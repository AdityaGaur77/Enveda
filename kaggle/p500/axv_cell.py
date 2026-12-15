# ===== ours (this notebook): adduct evidence in the virtual tier's comparison =====
# Virtual structures are compared with the pipeline's answers on fingerprint and spectrum scores only. Here APRIOR's models (which adducts
# a molecule with this structure is recorded with) score both sides. Differences are taken to the current leader, clipped to +-4 nats.
_AXV_MODE = 'gate'      # 'add': add the evidence to every comparison; 'gate': set the margin a virtual structure needs for rank 1
_AXV_W, _AXV_CLIP, _AXV_N = 0.25, 4.0, 40   # 0.25 score units per nat = the weight of the tier's own learned prior (W_LP)
_AXV_STATS = dict(molecules=0, scored=0, rank1_changed=0, lists_changed=0, errors=0)


def _axv_state():
    if globals().get('_AXV_STATE') is not None:            # full run: kept by the APRIOR cell
        return globals()['_AXV_STATE']
    if all(k in globals() for k in ('_ap_models', '_ap_f', '_ap_seen')):   # short commit: APRIOR's small dry-run models
        return globals()['_ap_models'], globals()['_ap_f'], globals()['_ap_seen']
    return None


def _axv_delta(mid, tower, virt):
    """Log-likelihood of the recorded adducts minus the leader's, per structure (clipped; unknown = 0), or None."""
    st = _axv_state()
    if st is None:
        return None
    models, feats, seen = st
    if mid not in seen or not (seen[mid] & set(_AP_TA)):
        return None
    ll = ap_loglik(models, feats, list(tower) + list(virt), {a: (a in seen[mid]) for a in _AP_OBS})
    if ll[0] is None:
        return None
    d = [0.0 if v is None else max(-_AXV_CLIP, min(_AXV_CLIP, v - ll[0])) for v in ll]
    return d[:len(tower)], d[len(tower):]


def _axv_merge(merge, mid, tower, d, rule, strict):
    """The tier's merge with the adduct evidence; the tier's own merge on any problem."""
    base = merge(tower, d, rule)
    _AXV_STATS['molecules'] += 1
    try:
        keys = d.get('tower_keys') or []
        if len(keys) != len(tower) or not tower or not d['smiles']:
            return base
        r = _axv_delta(str(mid), tower, d['smiles'][:_AXV_N])
        if r is None:
            return base
        dt, dv = r
        _AXV_STATS['scored'] += 1
        if _AXV_MODE == 'add':
            sd, d2 = d['fz_sd'] or 1.0, dict(d)
            d2['tower_fz'] = [f if f is None else f + sd * _AXV_W * x for f, x in zip(d['tower_fz'], dt)]
            d2['s'] = [s + _AXV_W * (dv[j] if j < len(dv) else 0.0) for j, s in enumerate(d['s'])]
            out = merge(tower, d2, rule)
        else:
            have = set(k for k in keys if k)
            j = next((j for j, k in enumerate(d['keys'][:_AXV_N]) if k not in have), None)
            x = 0.0 if j is None else dv[j]
            c1 = 1.25 if x >= 0.5 else (2.0 if x <= -1.5 else rule['c1'])
            out = merge(tower, d, dict(rule, c1=c1))
        assert 1 <= len(out) <= 25 and len(set(out)) == len(out) and all(isinstance(t, str) and t and ';' not in t for t in out)
        _AXV_STATS['rank1_changed'] += out[0] != base[0]
        _AXV_STATS['lists_changed'] += out != base
        return out
    except Exception as e:
        _AXV_STATS['errors'] += 1
        if strict:
            raise
        print('[axv] kept the tier\'s own merge for', mid, repr(e)[:200], flush=True)
        return base


assert all(k in globals() for k in ('ap_loglik', '_AP_OBS', '_AP_TA')), 'the APRIOR cell must run first'
print('[axv] mode', _AXV_MODE, '| APRIOR models', 'full run' if globals().get('_AXV_STATE') is not None else ('commit dry run' if _axv_state() is not None else 'absent: the tier runs as published'), flush=True)
