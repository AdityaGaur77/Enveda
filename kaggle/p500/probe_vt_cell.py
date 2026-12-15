# ----- PROBE vt: virtual-tier rows outside the final top 25 (vt_lists.json of the VT cell) -----
# Source = the VT channel's kept rows per molecule (50, in channel order after its neural rerank), minus everything in
# the final list (pipeline answers and inserted VT rows). Score x125 ~ truths VT generates but our merge leaves out
# (incl. the molecules the 'notrestpos' stratum never lets VT touch). Tags: 'chg' = VT changed this list, 'same' = not.


def _pr_load_vt(base, work):
    p = os.path.join(work, 'vt_lists.json')
    if not os.path.isfile(p):
        raise FileNotFoundError('vt_lists.json')
    R = json.load(open(p)); bv = os.path.join(work, 'submission_before_vt.csv')
    pre = _pr_parse(open(bv, 'rb').read()) if os.path.isfile(bv) else {}
    src = {}
    for mid, L in base.items():
        d = R.get(mid)
        if d:
            tag = 'chg' if pre.get(mid, L) != L else 'same'
            src[mid] = [(s, tag) for s in d.get('smiles') or []]
    return src, dict(vt_molecules=len(R), vt_changed_lists=sum(pre.get(m, L) != L for m, L in base.items()) if pre else None)


_pr_audit = _pr_run('vt', _pr_load_vt)
