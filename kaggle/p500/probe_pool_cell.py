# ----- PROBE pool: the 0.465 pipeline's own candidates just below the cut (e004_candidate_inputs.json) -----
# Source = the frozen pipeline's preserved lists, interleaved rank by rank in outsiders.py order: fusion overflow (fused
# ranks 26-40), Engine 2, Engine-1 tail (top 60: COCONUT/LOTUS pool + library), PubChem channel. Everything already in the
# final top 25 is skipped, so the probe = "ranks 26-50" of our pools. Score x125 ~ truths there (1/rank weighted).
# (nn480-probe26 did the same, sequentially, on the nn480 line: 0.000.) e004 exists only in the full rerun.


def _pr_load_pool(base, work):
    p = os.path.join(work, 'e004_candidate_inputs.json')
    if not os.path.isfile(p):
        raise FileNotFoundError('e004_candidate_inputs.json')
    P = json.load(open(p))
    src = {}
    for mid in base:
        lists = [('overflow', P.get('fusion_overflow', {}).get(mid) or []),
                 ('engine2', (P.get('engine2', {}).get(mid) or {}).get('smiles') or []),
                 ('main_tail', P.get('base_tail', {}).get(mid) or []),
                 ('pubchem', (P.get('pubchem', {}).get(mid) or {}).get('pc') or [])]
        depth = max(len(v) for _, v in lists)
        src[mid] = [(str(v[r]), t) for r in range(depth) for t, v in lists if r < len(v)]
    return src, dict(e004_molecules=len(P.get('prefusion', {})))


_pr_audit = _pr_run('pool', _pr_load_pool, rerun_only=('e004_candidate_inputs.json',))
