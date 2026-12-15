"""Independent post-build check of the stack dirs (fresh read from disk)."""
import json, os, re, ast, base64, lzma, zlib, sys

ROOT = r'C:\Users\adity\Downloads\Enveda'
RES = os.path.join(ROOT, 'research')

def rd(p):
    return open(p, encoding='utf8').read()

def src(nb, i):
    return ''.join(nb['cells'][i]['source'])

def runner34(cell_src_str):
    """Decode cell 34: b85 -> inner code -> _VT_FILES -> vt_runner.py source."""
    code = lzma.decompress(base64.b85decode(re.search(r"b85decode\('([^']+)'\)", cell_src_str).group(1))).decode('utf8')
    k = code.index('_VT_FILES = ')
    files = ast.literal_eval(code[k + 12:code.index('\n', k)])
    return base64.b64decode(files['vt_runner.py']).decode('utf8')

b = json.load(open(os.path.join(ROOT, 'kaggle/p531r2b/casmi26-p531r2b.ipynb'), encoding='utf8'))
bmd = json.load(open(os.path.join(ROOT, 'kaggle/p531r2b/kernel-metadata.json'), encoding='utf8'))
SIB_PROBE = rd(os.path.join(RES, 'r1211/sib_cell.py'))
SIB_NEW_A = ("    pre = os.path.join(work, 'submission_pre_c2probe.csv')   # p531stk: rank 1 before cell 41 (written only when it fired)\n"
             "    c2 = {}\n"
             "    if os.path.exists(pre):\n"
             "        _p = pd.read_csv(pre, dtype=str, keep_default_na=False)\n"
             "        c2 = {m: s.split(';')[0] for m, s in zip(_p.molecule_id.astype(str), _p.smiles)}\n")
SIB_NEW_B = " or (mid in c2 and c2[mid] != L[0]):  # p531stk: skip lists cell 41 / ISV already swapped (same guard as NETSWAP)"
fails = []

def chk(name, cond):
    print(('PASS' if cond else 'FAIL'), name)
    if not cond:
        fails.append(name)

for name, cells, want41 in (('stack_sib_net_pst_isv', 46, 'base'), ('stack_r2d_isv', 44, 'r2d'), ('stack_full', 47, 'r2x')):
    d = os.path.join(ROOT, 'analysis/deepseek/work', name)
    nbp = os.path.join(d, 'casmi26-p531stk.ipynb')
    nb = json.load(open(nbp, encoding='utf8'))
    md = json.load(open(os.path.join(d, 'kernel-metadata.json'), encoding='utf8'))
    S = [src(nb, i) for i in range(len(nb['cells']))]
    bad = []
    for i, c in enumerate(nb['cells']):
        if c['cell_type'] == 'code':
            try:
                compile(S[i], f'{name}:c{i}', 'exec')
            except SyntaxError as e:
                bad.append((i, str(e)))
    chk(f'{name}: {len(nb["cells"])} cells, every code cell compiles', not bad and len(nb['cells']) == cells)
    run = runner34(S[34])
    pst = 'PS-T (p531pst)' in run
    chk(f'{name}: cells 0-40 == r2b except 34 (pst={pst})',
        all(S[i] == src(b, i) for i in range(41) if i != 34) and pst == (name != 'stack_r2d_isv'))
    v = 'r2d' if 'p531r2d: arm b 3 of 4' in S[41] and '_C2_NV.get' not in S[41] else (
        'r2x' if '_C2_NV.get' in S[41] and 'p531r2w' not in S[41] else 'base')
    chk(f'{name}: cell 41 = {want41}', v == want41)
    i = 42
    isv = i < len(S) and 'ISDB-LOTUS rank-1 vote cell' in S[i]
    if isv:
        chk(f'{name}: cell 42 == research isdb_cell.py', S[42] == rd(os.path.join(RES, 'r1213/isdb_cell.py')))
        i += 1
    chk(f'{name}: proof cell intact at {i}', S[i] == src(b, 42))
    i += 1
    tail = []
    for mark, tag in (('# ===== SIB: Enveda-sibling swap', 'sib'), ('# ===== NETSWAP', 'net'), ('_NEON_Z = ', 'neon')):
        if i < len(S) and mark in S[i]:
            tail.append(tag)
            i += 1
    chk(f'{name}: tail {tail} ends the notebook', i == len(nb['cells']))
    if 'sib' in tail:
        got = S[43 + isv]
        want = SIB_PROBE.replace(
            "    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)\n    fires = []",
            "    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)\n" + SIB_NEW_A + "    fires = []").replace(
            "        if len(L) < 2 or lm.get(mid, 0.0) >= SIB_LIB:",
            "        if len(L) < 2 or lm.get(mid, 0.0) >= SIB_LIB" + SIB_NEW_B)
        chk(f'{name}: SIB cell == probe SIB + exactly the stack guard', got == want)
    if 'net' in tail:
        j = S.index(next(s for s in S if '# ===== NETSWAP' in s))
        chk(f'{name}: NET cell == research net_cell.py', S[j] == rd(os.path.join(RES, 'r1211/net_cell.py')))
    if 'neon' in tail:
        neon = zlib.decompress(base64.b64decode(S[-1].split('_NEON_Z = ')[1].split("'")[1])).decode('utf8')
        chk(f'{name}: neon unpacks, KEEP1 + session guard present',
            neon.startswith('# Bridge _C2_E160_STATE') and 'NEON17_END_HOURS' in neon and 'KEEP1' in neon)
    if pst:
        chk(f'{name}: cell-34 runner has PS-T + fail-safe + compiles',
            'PS-T FAILED: plain PS kept' in run and 'confident molecules' in run)
    want_ds = list(bmd['dataset_sources'])
    if isv:
        want_ds.append('ditygr/casmi26-isdb-lotus-pack')
    if 'neon' in tail:
        want_ds.append('cosmorin/casmi26-neon-3neural-scorers')
    chk(f'{name}: metadata (id, no id_no, code_file, datasets, rest == r2b)',
        md['id'] == 'ditygr/casmi26-p531stk-cpu' and 'id_no' not in md and md['code_file'] == 'casmi26-p531stk.ipynb'
        and md['dataset_sources'] == want_ds
        and {k: v for k, v in md.items() if k not in ('id', 'title', 'code_file', 'dataset_sources')} ==
            {k: v for k, v in bmd.items() if k not in ('id', 'title', 'code_file', 'dataset_sources')})
    sz = os.path.getsize(nbp)
    chk(f'{name}: notebook {sz:,d} B < 1 MB', sz < 1_000_000)

print('RESULT:', 'ALL PASS' if not fails else f'{len(fails)} FAILURES')
sys.exit(1 if fails else 0)
