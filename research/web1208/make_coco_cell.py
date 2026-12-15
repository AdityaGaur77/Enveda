"""Builds research/web1208/deep_cell_coco.py from analysis/deepseek/deep_cell.py (COCONUT pool, weak group, slots 2-11)."""
p = 'research/web1208/deep_cell_coco.py'
s = open('analysis/deepseek/deep_cell.py', encoding='utf8').read()
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:60]
    s = s.replace(a, b)
rep("# ===== ours (p531dp): DEEP same-formula rescoring with CrossPhys + V11, outsider insert =====",
    "# ===== ours (p531co): COCONUT same-formula rescoring (CP+V11) in the WEAK group only, outsiders at ranks 2-11 =====\n"
    "# web1208 T3/T6: 209 leak-free NP molecules, all COCONUT same-formula structures (median 34): CP+V11 top25 .947, top1 .32\n"
    "# (random .62/.05). Weak group = truth at rank 1 or absent (ranks 2-25 hold ~0.001), so a fill there costs ~nothing.")
rep("DP_SRC = 'pubchem'  ", "DP_SRC = 'coco'  ")
rep("DP_SLOTS = (2, 4, 6) ", "DP_SLOTS = tuple(range(2, 12))")
rep("DP_MAX_SPEC = 4\n", "DP_MAX_SPEC = 4\nDP_WEAK_ONLY = True       # rerun: only lists in the notebook's _weak_group() (cell 38)\n")
rep("""    if DP_SRC == 'vt':""", """    if DP_SRC == 'coco':   # v2 pool (in the V4G assets): src 2 = COCONUT, 3 = COCONUT-2026 add-on
        pm = f('casmi26-v2-pool/pool_meta.parquet') or next((q for q in sorted(_DPP('/kaggle/input').rglob('pool_meta.parquet'))
                                                             if q.parent.name.endswith('casmi26-v2-pool')), None)
        p.update(pcm=pm, pco=None, pcs=None, pck=None, san=None)
        miss = [k for k, v in p.items() if v is None and k not in ('v11fn', 'v10fn', 'pco', 'pcs', 'pck', 'san')]
        if miss:
            raise RuntimeError(f'deep stage inputs missing: {miss}')
        return p
    if DP_SRC == 'vt':""")
rep("""    _dp_init(paths, threads)
    _DPW['pcm']""", """    _dp_init(paths, threads)
    if DP_SRC == 'coco':
        pm = _dpd.read_parquet(paths['pcm'], columns=['key', 'smiles', 'formula', 'src'])
        pm = pm[pm.src >= 2].drop_duplicates('key')
        _DPW['coco'] = {f: list(zip(g.key, g.smiles)) for f, g in pm.groupby('formula')}
        _DPW['pck'] = 'coco'
        return
    _DPW['pcm']""")
rep("        win = _dp_window(exact, ppm)\n", "        win = _DPW['coco'].get(fl, []) if DP_SRC == 'coco' else _dp_window(exact, ppm)\n")
rep("""        tasks = [(m, lists[m][:25], rows.get(m, [])[:DP_MAX_SPEC], DP_DEPTH, DP_PPM) for m in mids
                 if len(lists.get(m, [])) >= 1 and rows.get(m) and lib.get(m, 0.0) < DP_LIB_GUARD]""",
"""        weak = g['_weak_group'](str(work)) if (rerun and DP_WEAK_ONLY) else None
        audit['n_weak'] = None if weak is None else len(weak)
        tasks = [(m, lists[m][:25], rows.get(m, [])[:DP_MAX_SPEC], DP_DEPTH, DP_PPM) for m in mids
                 if len(lists.get(m, [])) >= 1 and rows.get(m) and lib.get(m, 0.0) < DP_LIB_GUARD
                 and (weak is None or str(m) in weak)]""")
open(p, 'w', encoding='utf8').write(s)
print('ok')
