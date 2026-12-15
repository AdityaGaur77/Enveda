"""N2 stack builder (TASK_N2_STACK, 12-11): build the "stack of winners" from p531r2b + chosen rule cells.

Usage (from the repo root):
  python analysis/deepseek/n2_stack_builder.py <rule> [<rule> ...] [--name NAME] [--slug p531stk]
  python analysis/deepseek/n2_stack_builder.py --selftest

Rules: r2d r2w r2x (cell-41 variants, mutually exclusive), isv (ISDB vote cell inserted at 42),
       sib net (cells appended, canonical order sib -> net), pst (cell-34 vt_runner PS-T patch),
       neon aka r2c (packed 12-arch KEEP1 cell appended last). Aliases: p531<rule>.
Given {r2d, r2w} it builds r2x (r2x is DEFINED as r2d + r2w); any other cell-41 pair is rejected.

Output: analysis/deepseek/work/stack_<name>/ = copy of kaggle/p531r2b + the chosen cells,
id ditygr/casmi26-<slug>-cpu (default ditygr/casmi26-p531stk-cpu), no id_no, merged dataset_sources,
notebook < 1 MB (auto-compacts markdown + separators if needed), every code cell compiles (incl. the
cell-34 lzma blob and the packed neon cell). Canonical cell order (order effects, see n2_stack.md):
  cell 34 [pst] -> cell 41 [r2d|r2w|r2x] -> cell 42 [isv] -> proof cell -> sib -> net -> neon.
Never pushes. Reads kaggle/ + research/; writes only under analysis/deepseek/work/.
"""
import argparse
import ast
import base64
import hashlib
import json
import lzma
import os
import re
import shutil
import sys
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
K = os.path.join(ROOT, 'kaggle')
RES = os.path.join(ROOT, 'research')
OUT = os.path.join(ROOT, 'analysis', 'deepseek', 'work')
BASE = 'p531r2b'
SIZE_LIMIT = 1_000_000

# ---- cell 41 variant edits (verbatim from kaggle/tools/build_1211.py + the p531r2w sel line) ----
CHK = "            if not all(_c2m.isfinite(x) for x in rc) or not all(x > y for x, y in zip(rc, rl)):\n"
CHK_NEW = ("            globals().setdefault('_C2_NV', {})[(mid, c)] = sum(x > y for x, y in zip(rc, rl)) if all(_c2m.isfinite(x) for x in rc) else 0  # p531r2d: votes\n"
           "            if not all(_c2m.isfinite(x) for x in rc) or sum(x > y for x, y in zip(rc, rl)) < (3 if arm == 'b' else 4):  # p531r2d: arm b 3 of 4\n")
SEL = "x['mid'] not in sets[C2_ARM]][:15]  # p531r2b: add non-weak ICE-covered rank-2 swaps, cap 15"
SEL_D = "x['mid'] not in sets[C2_ARM]][:30]  # p531r2d: non-weak rank-2 swaps, 3 of 4 neural, cap 30"
SEL_X = ("x['mid'] not in sets[C2_ARM]][:30] + [x for x in fires['b'] if x.get('weak') is True and x['mid'] not in sets[C2_ARM]"
         " and _C2_NV.get((x['mid'], x['chal']), 0) == 4][:15]  # p531r2x: non-weak 3 of 4 cap 30 + weak 4 of 4 cap 15")
SEL_W = ("x['mid'] not in sets[C2_ARM]][:15] + [x for x in fires['b'] if x.get('weak') is True and x['mid'] not in sets[C2_ARM]"
         "][:15]  # p531r2w: r2b + the same rank-2 swap on weak ICE-covered lists (own cap 15)")

# ---- SIB stack guard: the minimal fix for the known p531max conflict (SIB after ISV did not skip
# lists ISV already swapped). Same guard NETSWAP already uses (rank 1 vs submission_pre_c2probe.csv);
# inert when cell 41 did not fire, and on the bench SIB has 0 fire overlap with r2b (R4_SIBCHECK). ----
SIB_OLD_A = "    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)\n    fires = []\n"
SIB_NEW_A = ("    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)\n"
             "    pre = os.path.join(work, 'submission_pre_c2probe.csv')   # p531stk: rank 1 before cell 41 (written only when it fired)\n"
             "    c2 = {}\n"
             "    if os.path.exists(pre):\n"
             "        _p = pd.read_csv(pre, dtype=str, keep_default_na=False)\n"
             "        c2 = {m: s.split(';')[0] for m, s in zip(_p.molecule_id.astype(str), _p.smiles)}\n"
             "    fires = []\n")
SIB_OLD_B = "        if len(L) < 2 or lm.get(mid, 0.0) >= SIB_LIB:\n"
SIB_NEW_B = ("        if len(L) < 2 or lm.get(mid, 0.0) >= SIB_LIB or (mid in c2 and c2[mid] != L[0]):"
             "  # p531stk: skip lists cell 41 / ISV already swapped (same guard as NETSWAP)\n")

# ---- PS-T patch for the cell-34 vt_runner (verbatim from kaggle/tools/build_pst.py) ----
PST_ANCHOR = "            vc._PS = dict(lib=_lib, pk=_pk, w=float(PS.get('w', 2.0)), minm=int(PS.get('minm', 4)))\n"
PST_SRC = '''            try:   # PS-T (p531pst): confident test molecules lend their own spectra to the pool parent equal to their rank 1
                _ev = os.path.join(os.path.dirname(os.path.abspath(SUB)), 'frozen_candidate_evidence.parquet')
                _lmx = pd.read_parquet(_ev, columns=['molecule_id', 'library_max']).groupby('molecule_id').library_max.max().to_dict()
                _ck = {}
                for _m, _v in _lmx.items():
                    _L = TOWER.get(str(_m))
                    if _v is not None and float(_v) >= 0.825 and _L:
                        _k0 = chem.score_key(_L[0])
                        if _k0:
                            _ck[_k0] = str(_m)
                _qs = {str(_m): _q for _m, _q in PSQ.items()}
                _pm2 = pd.read_parquet(os.path.join(POOL_DIR, 'pool_meta.parquet'), columns=['pid', 'key'])
                _pm2 = _pm2[_pm2.key.isin(set(_ck))]
                _npst = 0
                for _p, _k in zip(_pm2.pid.values, _pm2.key.values):
                    _mq = _qs.get(_ck.get(_k))
                    if not _mq or int(_p) in _pk:
                        continue
                    _tk = 'PST:' + _ck[_k]
                    for _ad, _c in _mq.items():
                        _lib[(_tk, _ad)] = _c
                    _pk[int(_p)] = _tk; _npst += 1
                print(f'PS-T: {len(_ck)} confident molecules, {_npst} pool parents given a test spectrum', flush=True)
            except Exception:
                import traceback; traceback.print_exc(); print('PS-T FAILED: plain PS kept', flush=True)
'''

DS_ISV = 'ditygr/casmi26-isdb-lotus-pack'
DS_NEON = 'cosmorin/casmi26-neon-3neural-scorers'


def rd(path):
    with open(path, encoding='utf8') as f:
        return f.read()


def nb_path(slug):
    d = os.path.join(K, slug)
    return os.path.join(d, [f for f in os.listdir(d) if f.endswith('.ipynb')][0])


def load_nb(slug):
    return json.load(open(nb_path(slug), encoding='utf8'))


def cell_src(nb, i):
    return ''.join(nb['cells'][i]['source'])


def sib_cell():
    """SIB cell for stacks: sib_cell.py + the upstream-swap guard (SIB_OLD_A/B -> SIB_NEW_A/B)."""
    s = rd(os.path.join(RES, 'r1211', 'sib_cell.py'))
    assert s.count(SIB_OLD_A) == 1 and s.count(SIB_OLD_B) == 1, 'sib_cell.py anchors drifted'
    return s.replace(SIB_OLD_A, SIB_NEW_A).replace(SIB_OLD_B, SIB_NEW_B)


def neon_packed():
    """The r2c cell: cosmorin notebook code cell 39, zlib+b64 packed (verbatim build_1211 recipe)."""
    c = json.load(open(os.path.join(RES, 'r1211', 'cosmorin', 'how-to-reach-silver-casmi26-0-532-reproduction.ipynb'), encoding='utf8'))
    neon = ''.join([x for x in c['cells'] if x['cell_type'] == 'code'][39]['source'])
    assert neon.startswith('# Bridge _C2_E160_STATE'), neon[:60]
    packed = ("import zlib as _nz, base64 as _nb\n_NEON_Z = '" + base64.b64encode(zlib.compress(neon.encode('utf-8'), 9)).decode()
              + "'\nexec(compile(_nz.decompress(_nb.b64decode(_NEON_Z)).decode('utf-8'), 'neon17_cell', 'exec'), globals())\n")
    assert zlib.decompress(base64.b64decode(packed.split("'")[1])).decode('utf-8') == neon
    return packed


def patch_pst_cell34(src, slug):
    """Rewrite the cell-34 lzma+b85 blob so vt_runner carries PS-T (verbatim build_pst.py logic)."""
    m = re.search(r"b85decode\('([^']+)'\)", src)
    code = lzma.decompress(base64.b85decode(m.group(1))).decode('utf-8')
    i = code.index('_VT_FILES = ')
    files = ast.literal_eval(code[i + 12:code.index('\n', i)])
    old_b64 = files['vt_runner.py']
    run = base64.b64decode(old_b64).decode('utf-8')
    assert run.count(PST_ANCHOR) == 1, 'vt_runner anchor drifted'
    run2 = run.replace(PST_ANCHOR, PST_SRC + PST_ANCHOR)
    compile(run2, 'vt_runner', 'exec')
    new_b64 = base64.b64encode(run2.encode('utf-8')).decode()
    assert code.count(old_b64) == 1
    code2 = code.replace(old_b64, new_b64)
    compile(code2, slug, 'exec')
    nb_code = code2.encode('utf-8')
    old_hash = hashlib.sha256(lzma.decompress(base64.b85decode(m.group(1)))).hexdigest()
    s = src.replace(m.group(1), base64.b85encode(lzma.compress(nb_code)).decode())
    assert s.count(old_hash) == 1, 'cell 34 sha anchor drifted'
    s = s.replace(old_hash, hashlib.sha256(nb_code).hexdigest())
    compile(s, slug, 'exec')
    return s


def code_cell(code):
    compile(code, 'stack_cell', 'exec')
    return dict(cell_type='code', execution_count=None, metadata={}, outputs=[], source=code.splitlines(keepends=True))


def stack_cells(rules):
    """Copy of p531r2b with the chosen rule cells applied, in canonical order."""
    nb = load_nb(BASE)
    base = [cell_src(nb, i) for i in range(len(nb['cells']))]
    # cell 41 variant (mutual exclusion resolved in validate_rules)
    v = next((r for r in ('r2d', 'r2w', 'r2x') if r in rules), None)
    if v is not None:
        s = base[41]
        for o, n in {'r2d': [(CHK, CHK_NEW), (SEL, SEL_D)], 'r2w': [(SEL, SEL_W)], 'r2x': [(CHK, CHK_NEW), (SEL, SEL_X)]}[v]:
            assert s.count(o) == 1, (v, o[:60])
            s = s.replace(o, n)
        compile(s, 'cell41', 'exec')
        nb['cells'][41]['source'] = s.splitlines(keepends=True)
    # isv: new cell at index 42 (after the swap cell, before the proof cell), like p531isv
    if 'isv' in rules:
        nb['cells'].insert(42, code_cell(rd(os.path.join(RES, 'r1213', 'isdb_cell.py'))))
    # appended cells, canonical order (sib before net: net's pre-file guard then skips sib's swaps)
    for r in ('sib', 'net', 'neon'):
        if r in rules:
            nb['cells'].append(code_cell(sib_cell() if r == 'sib' else (rd(os.path.join(RES, 'r1211', 'net_cell.py')) if r == 'net' else neon_packed())))
    # pst: patch the cell-34 vt_runner blob (index stable: 34 < 41)
    if 'pst' in rules:
        nb['cells'][34]['source'] = patch_pst_cell34(cell_src(nb, 34), 'pst').splitlines(keepends=True)
    return nb, base


RULE_DATASETS = {'isv': [DS_ISV], 'neon': [DS_NEON]}
CANON = ('pst', 'r2d', 'r2w', 'r2x', 'isv', 'sib', 'net', 'neon')
ALIASES = {f'p531{r}': r for r in CANON}
ALIASES.update({'r2c': 'neon', 'p531r2c': 'neon'})


def validate_rules(given):
    rules, notes = [], []
    for g in given:
        r = ALIASES.get(g, g)
        if r in ('sn', 'p531sn'):
            raise SystemExit("sn is itself a stack: pass 'sib net' (canonical order is applied automatically)")
        if r in ('max', 'p531max'):
            raise SystemExit("max is itself a stack: pass 'r2x isv sib net'")
        if r not in CANON:
            raise SystemExit(f'unknown rule {g!r}; known: {", ".join(CANON)} (aliases p531<rule>, r2c=neon)')
        if r not in rules:
            rules.append(r)
        else:
            notes.append(f'duplicate {r} ignored')
    variants = [r for r in rules if r in ('r2d', 'r2w', 'r2x')]
    if len(variants) > 1:
        if sorted(variants) == ['r2d', 'r2w']:
            rules = ['r2x' if r in ('r2d', 'r2w') else r for r in rules]
            rules = list(dict.fromkeys(rules))
            notes.append('r2d + r2w collapsed to r2x (r2x is defined as r2d + r2w)')
        else:
            raise SystemExit(f'cell-41 variants are mutually exclusive, got {variants} '
                             f'(r2d+r2w would be r2x; r2x alone already contains the other two)')
    if 'r2b' in given or 'p531r2b' in given:
        notes.append('r2b is the base; no cell-41 variant selected' if not variants else 'r2b ignored: a cell-41 variant was given')
    return rules, notes


def build_stack(rules, name, slug='p531stk'):
    rules, notes = validate_rules(rules)
    given_order = list(rules)
    rules = [r for r in CANON if r in rules]                     # canonical application order
    nb, base = stack_cells(rules)
    d = os.path.join(OUT, f'stack_{name}')
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    p = os.path.join(d, f'casmi26-{slug}.ipynb')
    json.dump(nb, open(p, 'w', encoding='utf8'), ensure_ascii=False, indent=1)
    if os.path.getsize(p) >= SIZE_LIMIT - 500:                   # r2c's compact recipe
        for c in nb['cells']:
            if c['cell_type'] == 'markdown':
                c['source'] = []
        json.dump(nb, open(p, 'w', encoding='utf8'), ensure_ascii=False, separators=(',', ':'))
    sz = os.path.getsize(p)
    assert sz < SIZE_LIMIT, sz
    # metadata: r2b's, id per TASK_N2_STACK, no id_no, merged dataset_sources
    md = json.load(open(os.path.join(K, BASE, 'kernel-metadata.json'), encoding='utf8'))
    md.pop('id_no', None)
    md['id'] = f'ditygr/casmi26-{slug}-cpu'
    md['title'] = f'casmi26-{slug} cpu'
    md['code_file'] = f'casmi26-{slug}.ipynb'
    ds = list(md.get('dataset_sources', []))
    for r in rules:
        for x in RULE_DATASETS.get(r, []):
            if x not in ds:
                ds.append(x)
    md['dataset_sources'] = ds
    json.dump(md, open(os.path.join(d, 'kernel-metadata.json'), 'w'), indent=1)
    verify(nb, base, rules, slug)
    print(f'stack_{name}: {sz:,d} B, {len(nb["cells"])} cells, id {md["id"]}')
    for n in notes:
        print('  note:', n)
    for r in rules:
        print(f'  {r:4s} -> ' + RULE_DOC[r]['where'])
    return d


def verify(nb, base, rules, slug):
    """Every code cell compiles; untouched cells byte-equal to r2b; layout matches the canonical order."""
    srcs = [cell_src(nb, i) for i in range(len(nb['cells']))]
    for i, c in enumerate(nb['cells']):
        if c['cell_type'] == 'code':
            compile(srcs[i], f'{slug}:cell{i}', 'exec')
    for i in range(41):
        if i == 34 and 'pst' in rules:
            code = lzma.decompress(base64.b85decode(re.search(r"b85decode\('([^']+)'\)", srcs[34]).group(1))).decode('utf-8')
            compile(code, 'vt_runner', 'exec')
            k = code.index('_VT_FILES = ')
            files = ast.literal_eval(code[k + 12:code.index('\n', k)])
            assert 'PS-T (p531pst)' in base64.b64decode(files['vt_runner.py']).decode()
            continue
        assert srcs[i] == base[i], f'cell {i} drifted from r2b'
    i = 42
    if 'isv' in rules:
        assert 'ISDB-LOTUS rank-1 vote cell' in srcs[i] and srcs[i] == rd(os.path.join(RES, 'r1213', 'isdb_cell.py'))
        i += 1
    assert srcs[i] == base[42], 'proof cell misplaced'
    i += 1
    for r, mark in (('sib', '# ===== SIB: Enveda-sibling swap'), ('net', '# ===== NETSWAP'), ('neon', '_NEON_Z = ')):
        if r in rules:
            assert mark in srcs[i], (r, i)
            i += 1
    assert i == len(nb['cells']), (i, len(nb['cells']))


RULE_DOC = {
    'r2d': dict(where='cell 41 edited (arm b 3-of-4 votes, non-weak cap 30)'),
    'r2w': dict(where='cell 41 edited (+ weak ICE-covered rank-2 swap, 4-of-4, cap 15)'),
    'r2x': dict(where='cell 41 edited (r2d + r2w)'),
    'isv': dict(where='new cell at 42 (ISDB-LOTUS rank-1 vote, cap 15) + ds ' + DS_ISV),
    'sib': dict(where='appended last+ (example-twin 1<->2 swap, cap 30, + stack guard)'),
    'net': dict(where='appended last (link-based 1<->2 swap, cap 30)'),
    'pst': dict(where='cell 34 vt_runner patched (PS-T test-spectrum parents)'),
    'neon': dict(where='appended last (12-arch ranks 2-25 KEEP1 re-sort, packed) + ds ' + DS_NEON),
}


def selftest():
    """Reproduce every existing probe's changed/added cells from r2b + research sources (read-only)."""
    ok = []

    def chk(name, cond):
        ok.append(bool(cond))
        print(('PASS' if cond else 'FAIL'), name)

    b = load_nb(BASE)
    b41, b42 = cell_src(b, 41), cell_src(b, 42)
    for v, edits in (('p531r2d', [(CHK, CHK_NEW), (SEL, SEL_D)]), ('p531r2w', [(SEL, SEL_W)]), ('p531r2x', [(CHK, CHK_NEW), (SEL, SEL_X)])):
        s = b41
        for o, n in edits:
            assert s.count(o) == 1, (v, o[:60])
            s = s.replace(o, n)
        chk(f'{v} cell 41 reproduced', s == cell_src(load_nb(v), 41))
    chk('p531isv cell 42 == research isdb_cell.py', cell_src(load_nb('p531isv'), 42) == rd(os.path.join(RES, 'r1213', 'isdb_cell.py')))
    chk('p531isv cell 43 == r2b proof cell 42', cell_src(load_nb('p531isv'), 43) == b42)
    chk('p531net cell 43 == research net_cell.py', cell_src(load_nb('p531net'), 43) == rd(os.path.join(RES, 'r1211', 'net_cell.py')))
    chk('p531sib cell 43 == research sib_cell.py (unpatched)', cell_src(load_nb('p531sib'), 43) == rd(os.path.join(RES, 'r1211', 'sib_cell.py')))
    patched = sib_cell()
    chk('stack SIB = probe SIB + exactly the 2 guard hunks',
        patched.replace(SIB_NEW_B, SIB_OLD_B).replace(SIB_NEW_A, SIB_OLD_A) == rd(os.path.join(RES, 'r1211', 'sib_cell.py')) and patched != rd(os.path.join(RES, 'r1211', 'sib_cell.py')))
    chk('p531sn cell 43/44 == sib/net cells', cell_src(load_nb('p531sn'), 43) == rd(os.path.join(RES, 'r1211', 'sib_cell.py'))
        and cell_src(load_nb('p531sn'), 44) == rd(os.path.join(RES, 'r1211', 'net_cell.py')))
    chk('p531r2c cell 43 == packed neon cell', cell_src(load_nb('p531r2c'), 43) == neon_packed())
    chk('p531pst cell 34 reproduced by patch_pst_cell34',
        patch_pst_cell34(cell_src(b, 34), 'pst') == cell_src(load_nb('p531pst'), 34))
    mx = load_nb('p531max')
    chk('p531max cell 41 == r2x cell 41', cell_src(mx, 41) == cell_src(load_nb('p531r2x'), 41))
    chk('p531max cell 42 == isv cell', cell_src(mx, 42) == rd(os.path.join(RES, 'r1213', 'isdb_cell.py')))
    chk('KNOWN CONFLICT: p531max cell 44 SIB lacks the stack guard', cell_src(mx, 44) == rd(os.path.join(RES, 'r1211', 'sib_cell.py')))
    print('selftest:', 'ALL PASS' if all(ok) else 'FAILURES', f'({sum(ok)}/{len(ok)})')
    return all(ok)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('rules', nargs='*', help='sib net isv pst r2d r2w r2x neon(r2c)')
    ap.add_argument('--name', default=None, help='stack_<name> dir name (default: rules joined by _)')
    ap.add_argument('--slug', default='p531stk', help='kernel slug (id ditygr/casmi26-<slug>-cpu, default p531stk)')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if not a.rules:
        ap.error('give at least one rule (or --selftest)')
    build_stack(a.rules, a.name or '_'.join(validate_rules(a.rules)[0]), a.slug)
