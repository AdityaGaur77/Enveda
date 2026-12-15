# v61: DUMP_ROWS helper. One row per candidate of a molecule's fused list (before the GLACIER/ICEBERG re-ordering),
# with the signals a learned final ranker can combine; final_rank (position in the submitted list, 99 = not in it) is
# added after the re-ordering. Written to /kaggle/working/rank_rows.parquet at the end of c19.
DUMP = []
def _rank_rows(mid, vs, e, fsm, fk, fsc, lm):
    m = str(mid)
    gl = gl_of(mid) or {}
    parts = {n: (d.get(m) or {}) for n, d in GL_PARTS.items()} if isinstance(GL_PARTS, dict) else {}
    ice = ICE_SCORES.get(m, {}) if isinstance(ICE_SCORES, dict) else {}
    p = PC.get(mid) if isinstance(PC, dict) else None
    pc_rank = {}
    if p and p.get('pc'):
        for i, x in enumerate(p['pc']):
            pc_rank.setdefault(chem.score_key(x) or x, i + 1)
    v_rank, e_rank = {}, {}
    for i, x in enumerate(vs):
        v_rank.setdefault(chem.score_key(x) or x, i + 1)
    for i, k in enumerate(e.get('keys') or []):
        e_rank.setdefault(k, i + 1)
    rows = []
    for i, (s, k, sc) in enumerate(zip(fsm, fk, fsc)):
        r = dict(mid=m, smiles=s, key=k, formula=_form2(s), fused_rank=i + 1, fused_score=float(sc),
                 v_rank=v_rank.get(k, 99), e_rank=e_rank.get(k, 99), pc_rank=pc_rank.get(k, 99),
                 gl=gl.get(s), ice=ice.get(s), lib_max=float(lm), pop=POPK.get(k) if isinstance(POPK, dict) else None)
        for n, d in parts.items():
            r[f'gl_{n}'] = d.get(s)
        rows.append(r)
    return rows
