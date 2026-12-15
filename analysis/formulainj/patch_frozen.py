"""Insert the FI cell into the pinned 0.465 notebook inside FROZEN_B64 and apply the two f39 hunks.

The ranked candidate list lives in the frozen 0.465 notebook, which runner.py executes in a subprocess; no cell appended
after the pipeline can reach it. So the only faithful way to put same-formula structures in front of the incumbent
ranker is to edit the frozen source itself and re-pin it. This script does exactly that, deterministically:

  1. decode FROZEN_B64 from the outer notebook,
  2. insert analysis/formulainj/fi_cell.py as a code cell immediately before `f39` ("all molecules -> base lists"),
     compressed (zlib+base64) so the outer notebook stays under Kaggle's ~1 MB upload limit,
  3. apply hunk A (stop hoisting pid<0 rows) and hunk B (audit hook) inside that same f39 cell,
  4. re-encode, recompute sha256, and rewrite the FROZEN_B64 / FROZEN_SHA256 literals in the outer notebook,
  5. blank the markdown prose if the result is still over 1,000,000 bytes (the rule make_variant.py already uses),
  6. assert the round-trip and that f39 still compiles.

usage:
    python analysis/formulainj/patch_frozen.py <in.ipynb> <out.ipynb> [--cell analysis/formulainj/fi_cell.py]
                                             [--no-compress] [--keep-markdown]

Nothing else is edited: the outer notebook's cell order, the VT cell and every other line stay byte-identical.
"""
import argparse
import ast
import base64
import hashlib
import json
import os
import re
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
ANCHOR_F39 = "'''all molecules -> base lists"
HUNK_A_OLD = (
    "            pid_ = np.asarray(pids_); isg_ = pid_ < 0\n"
    "            f_ = z_ + POOLPOP_MU * np.where(isg_, 0.0, POOL_POP[np.maximum(pid_, 0)])\n"
)
HUNK_A_NEW = (
    "            pid_ = np.asarray(pids_)\n"
    "            isg_ = np.array([p < 0 and k not in FI_KEYS for p, k in zip(pid_, keys)], bool)  # FI: don't hoist injected rows\n"
    "            mate_ = np.array([k in FI_KEYS for k in keys], bool)                               # FI: and give them no pool popularity\n"
    "            f_ = z_ + POOLPOP_MU * np.where(isg_ | mate_, 0.0, POOL_POP[np.maximum(pid_, 0)])\n"
)
HUNK_B_OLD = "    BASE[mid] = (smis, keys, lib_max, scs, forms)\n"
HUNK_B_NEW = ("    BASE[mid] = (smis, keys, lib_max, scs, forms)\n"
              "    FI_NOTE(mid, keys)                     # FI: which injected structures survived into the 25\n")
LIMIT = 1_000_000


def outer_literals(src):
    tree = ast.parse(src)
    vals = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ('FROZEN_B64', 'FROZEN_SHA256'):
                vals[node.targets[0].id] = ast.literal_eval(node.value)
    return vals


def cell_source(raw, compress):
    if not compress:
        return raw
    blob = base64.b64encode(zlib.compress(raw.encode('utf8'), 9)).decode('ascii')
    return ("# FI - same-formula candidates injected into Engine 1's pre-ranking list.\n"
            "# The payload is zlib-compressed because the frozen notebook is base64-embedded in a ~1 MB notebook;\n"
            "# analysis/formulainj/fi_cell.py is the readable source, byte-identical to what this decodes to.\n"
            "import base64 as _fi_b64, zlib as _fi_zl\n"
            f"exec(compile(_fi_zl.decompress(_fi_b64.b64decode('{blob}')), 'fi_cell.py', 'exec'))\n")


def patch(in_nb, out_nb, cell_path, compress=True, keep_markdown=False):
    outer = json.load(open(in_nb, encoding='utf8'))
    raw_cell = open(cell_path, encoding='utf8').read()
    compile(raw_cell, 'fi_cell.py', 'exec')
    cell_src = cell_source(raw_cell, compress)
    compile(cell_src, 'fi_stub.py', 'exec')

    holder = [i for i, c in enumerate(outer['cells'])
              if c['cell_type'] == 'code' and re.search(r"FROZEN_B64\s*=\s*['\"]", ''.join(c['source']))]
    assert len(holder) == 1, ('FROZEN_B64 cell', holder)
    old = outer_literals(''.join(outer['cells'][holder[0]]['source']))
    frozen = json.loads(base64.b64decode(old['FROZEN_B64']).decode('utf8'))

    at = [i for i, c in enumerate(frozen['cells'])
          if c['cell_type'] == 'code' and ''.join(c['source']).startswith(ANCHOR_F39)]
    assert len(at) == 1, ('f39 cell', at)
    f39 = at[0]
    src = ''.join(frozen['cells'][f39]['source'])
    assert src.count(HUNK_A_OLD) == 1, ('hunk A', src.count(HUNK_A_OLD))
    assert src.count(HUNK_B_OLD) == 1, ('hunk B', src.count(HUNK_B_OLD))
    src = src.replace(HUNK_A_OLD, HUNK_A_NEW).replace(HUNK_B_OLD, HUNK_B_NEW)
    compile(src, 'f39', 'exec')
    frozen['cells'][f39]['source'] = src.splitlines(keepends=True)
    frozen['cells'].insert(f39, dict(cell_type='code', metadata={}, execution_count=None, outputs=[],
                                     source=cell_src.splitlines(keepends=True)))

    raw = json.dumps(frozen, ensure_ascii=False).encode('utf8')
    b64 = base64.b64encode(raw).decode('ascii')
    sha = hashlib.sha256(raw).hexdigest()

    text = ''.join(outer['cells'][holder[0]]['source'])
    text, n1 = re.subn(r"FROZEN_B64\s*=\s*'[^']*'", "FROZEN_B64 = " + repr(b64), text)
    text, n2 = re.subn(r"FROZEN_SHA256\s*=\s*'[^']*'", "FROZEN_SHA256 = " + repr(sha), text)
    assert n1 == 1 and n2 == 1, (n1, n2)
    outer['cells'][holder[0]]['source'] = text.splitlines(keepends=True)

    # round-trip: the pin the notebook will assert on decodes to exactly the patched notebook
    check = outer_literals(text)
    assert check['FROZEN_SHA256'] == sha
    back = json.loads(base64.b64decode(check['FROZEN_B64']).decode('utf8'))
    assert len(back['cells']) == len(frozen['cells'])
    stub = ''.join(back['cells'][f39]['source'])
    assert stub.startswith('# FI - same-formula candidates')
    if compress:
        blob = re.search(r"b64decode\('([A-Za-z0-9+/=]+)'\)", stub).group(1)
        assert zlib.decompress(base64.b64decode(blob)).decode('utf8') == raw_cell
    patched = ''.join(back['cells'][f39 + 1]['source'])
    assert patched.startswith(ANCHOR_F39)
    assert 'FI_NOTE(mid, keys)' in patched and 'k not in FI_KEYS' in patched

    if not keep_markdown:
        stripped = json.dumps(outer, ensure_ascii=False).encode('utf8')
        if len(stripped) > LIMIT:
            for c in outer['cells']:
                if c['cell_type'] == 'markdown':
                    c['source'] = ''
    os.makedirs(os.path.dirname(os.path.abspath(out_nb)) or '.', exist_ok=True)
    json.dump(outer, open(out_nb, 'w', encoding='utf8'), ensure_ascii=False)

    print(f'frozen cells      {len(frozen["cells"])} (+1)   bytes {len(raw):,}  sha256 {sha[:16]}...')
    print(f'f39 index         {f39}  inserted FI cell at {f39} (compressed: {compress})')
    print(f'notebook size     {os.path.getsize(out_nb):,} bytes -> {out_nb}')
    return 0


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('dst')
    ap.add_argument('--cell', default=os.path.join(HERE, 'fi_cell.py'))
    ap.add_argument('--no-compress', action='store_true')
    ap.add_argument('--keep-markdown', action='store_true')
    a = ap.parse_args()
    sys.exit(patch(a.src, a.dst, a.cell, not a.no_compress, a.keep_markdown))
