# ----- PROBE graft: every graft product (class-3 generation) outside the final top 25 -----
# build.py prepends kaggle/p500/graft_cell.py patched: no auto-run, union parents (_GR_SIM, = graftu), rule thresholds
# unreachable (gr_run never edits submission.csv) and the product table kept in _GR['PR']. Source = products of the
# non-library molecules (library_max < 0.825, no ExtLib change, no parent spectrum >= 0.95), ordered by consensus
# (n_parents, parent modcos, graft score). Score x125 ~ truths graft generation reaches at all, independent of the rule.
# Needs dataset ditygr/casmi26-graft. Tags: number of parents (capped at 6).


def _pr_load_graft(base, work):
    a = gr_run(work=work, inp=_PR_INP, is_rerun=_PR_RERUN)
    assert a['status'] == 'applied' and a['changed'] == 0, a
    PR = _GR.get('PR')
    src = {}
    if PR is not None and len(PR):
        PR = PR.sort_values(['mid', 'n_parents', 'p_modcos', 'gscore'], ascending=[True, False, False, False], kind='stable')
        for mid, g in PR.groupby('mid', sort=False):
            src[str(mid)] = [(s, f'np{min(int(n), 6)}') for s, n in zip(g.smiles, g.n_parents)]
    return src, {f'graft_{k}': v for k, v in a.items() if k in ('protected', 'queried', 'with_parents', 'class12_skip', 'scored', 'sim_mols')}


_pr_audit = _pr_run('graft', _pr_load_graft)
