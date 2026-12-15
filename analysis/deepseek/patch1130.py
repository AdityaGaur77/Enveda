# patch1130.py — audits1130 Changes 1 & 3 as exact, verified string replaces.
#
# Target: kaggle/a511-nist-ext2/casmi26-a511-nist-ext2.ipynb (Stage 7 cell, `_apex_extlib_overlay`).
# Semantics: our builder does str.replace(old, new) on each code cell's joined source, so each
# `old` below is a substring of the joined cell source exactly as the notebook stores it.
#
#   P_STEREO — audits1130 §4 Change 1: Stage 7's `_to_k14` canonicalises WITHOUT
#     RemoveStereochemistry, so its key equals the scorer's pre-fix key on the stereo-pinned
#     tautomer class. Insert the stereo strip (the scorer strips before canonicalising).
#   P_FLOOR — audits1130 §4 Change 3: 1%-of-base-peak intensity floor on BOTH sides of the
#     Stage 7 extlib cosine (query build + reference masks of Sources A, B and C), per
#     bytetraveller's measurement (92% of peaks below 1% of base; 230 -> 14 peaks).
#
# The script checks every `old` occurs EXACTLY once across all code cells, applies the replaces
# to an in-memory copy, ast.parse-checks each patched cell, prints OK/FAIL per pair, and writes
# the patched notebook ONLY to analysis/deepseek/work/patch1130_check.ipynb.
#
# Run: py -3.11 -I -X utf8 analysis/deepseek/patch1130.py

import ast
import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

NB_PATH = r'kaggle/a511-nist-ext2/casmi26-a511-nist-ext2.ipynb'
OUT_PATH = r'analysis/deepseek/work/patch1130_check.ipynb'

# ── Change 1: stereo strip inside _apex_extlib_overlay's _to_k14 (cell 27, the try block).
# Old block (ternary form used by this notebook, indented 6/8 spaces):
_P_STEREO_OLD = (
    "      try:\n"
    "        mol = Chem.MolFromSmiles(smi)\n"
    "        _k14_cache[smi] = Chem.MolToInchiKey(_taut_enum.Canonicalize(mol))[:14] if mol is not None else ''\n"
    "      except Exception:\n"
    "        _k14_cache[smi] = ''\n"
)
_P_STEREO_NEW = (
    "      try:\n"
    "        mol = Chem.MolFromSmiles(smi)\n"
    "        if mol is not None:\n"
    "          Chem.RemoveStereochemistry(mol)  # audits1130 Change 1: match the scorer (strip stereo pre-canonicalisation)\n"
    "        _k14_cache[smi] = Chem.MolToInchiKey(_taut_enum.Canonicalize(mol))[:14] if mol is not None else ''\n"
    "      except Exception:\n"
    "        _k14_cache[smi] = ''\n"
)
P_STEREO = [(_P_STEREO_OLD, _P_STEREO_NEW)]

_FLOOR_NOTE = '  # 1% of base peak (audits1130 Change 3: bytetraveller floor)'

# ── Change 3, query build (cell 27, `ok = ...` then filter): floor query peaks at 1% of base.
# 4-space block inside `for r in te.itertuples(index=False):`.
_P_FLOOR_QUERY_OLD = (
    "    ok = (m > 0) & (it > 0) & (m <= prec + 0.5)\n"
    "    m, it = m[ok], it[ok]\n"
)
_P_FLOOR_QUERY_NEW = (
    "    ok = (m > 0) & (it > 0) & (m <= prec + 0.5)\n"
    "    if ok.any() and it[ok].max() > 0:\n"
    "      ok &= it >= 0.01 * float(it[ok].max())" + _FLOOR_NOTE + "\n"
    "    m, it = m[ok], it[ok]\n"
)

# ── Change 3, reference masks: the bare mask line occurs 3x (Sources A/B/C), so each old
# includes the source-unique asarray lines above it and the filter line below it. 10-space block.
_P_FLOOR_A_OLD = (
    "          mz_p = np.asarray(mz_all[idx], dtype=np.float64)\n"
    "          it_p = np.asarray(in_all[idx], dtype=np.float64)\n"
    "          mask = (mz_p > 0) & (it_p > 0)\n"
    "          mz_p, it_p = mz_p[mask], it_p[mask]\n"
)
_P_FLOOR_A_NEW = (
    "          mz_p = np.asarray(mz_all[idx], dtype=np.float64)\n"
    "          it_p = np.asarray(in_all[idx], dtype=np.float64)\n"
    "          mask = (mz_p > 0) & (it_p > 0)\n"
    "          if mask.any() and it_p[mask].max() > 0:\n"
    "            mask &= it_p >= 0.01 * float(it_p[mask].max())" + _FLOOR_NOTE + "\n"
    "          mz_p, it_p = mz_p[mask], it_p[mask]\n"
)
_P_FLOOR_B_OLD = (
    "          mz_p = np.asarray(row.mzs, dtype=np.float64)\n"
    "          it_p = np.asarray(row.intensities, dtype=np.float64)\n"
    "          mask = (mz_p > 0) & (it_p > 0)\n"
    "          mz_p, it_p = mz_p[mask], it_p[mask]\n"
)
_P_FLOOR_B_NEW = (
    "          mz_p = np.asarray(row.mzs, dtype=np.float64)\n"
    "          it_p = np.asarray(row.intensities, dtype=np.float64)\n"
    "          mask = (mz_p > 0) & (it_p > 0)\n"
    "          if mask.any() and it_p[mask].max() > 0:\n"
    "            mask &= it_p >= 0.01 * float(it_p[mask].max())" + _FLOOR_NOTE + "\n"
    "          mz_p, it_p = mz_p[mask], it_p[mask]\n"
)
_P_FLOOR_C_OLD = (
    "          mz_p = np.asarray(mz2_flat[st:en], dtype=np.float64)\n"
    "          it_p = np.asarray(in2_flat[st:en], dtype=np.float64)\n"
    "          mask = (mz_p > 0) & (it_p > 0)\n"
    "          mz_p, it_p = mz_p[mask], it_p[mask]\n"
)
_P_FLOOR_C_NEW = (
    "          mz_p = np.asarray(mz2_flat[st:en], dtype=np.float64)\n"
    "          it_p = np.asarray(in2_flat[st:en], dtype=np.float64)\n"
    "          mask = (mz_p > 0) & (it_p > 0)\n"
    "          if mask.any() and it_p[mask].max() > 0:\n"
    "            mask &= it_p >= 0.01 * float(it_p[mask].max())" + _FLOOR_NOTE + "\n"
    "          mz_p, it_p = mz_p[mask], it_p[mask]\n"
)
P_FLOOR = [
    (_P_FLOOR_QUERY_OLD, _P_FLOOR_QUERY_NEW),  # query build
    (_P_FLOOR_A_OLD, _P_FLOOR_A_NEW),          # Source A: GNPS rebuild
    (_P_FLOOR_B_OLD, _P_FLOOR_B_NEW),          # Source B: MassBank
    (_P_FLOOR_C_OLD, _P_FLOOR_C_NEW),          # Source C: extlib2
]

_LABELS = (
    ['P_STEREO'] * len(P_STEREO)
    + ['P_FLOOR'] * len(P_FLOOR)
)
_PAIRS = list(P_STEREO) + list(P_FLOOR)
_DESCS = (
    ['stereo-strip in Stage 7 _to_k14']
    + ['1% floor: query build', '1% floor: Source A ref mask',
       '1% floor: Source B ref mask', '1% floor: Source C ref mask']
)


def joined_source(cell):
    src = cell.get('source', '')
    return src if isinstance(src, str) else ''.join(src)


def main():
    with open(NB_PATH, encoding='utf-8') as f:
        nb = json.load(f)
    nb2 = json.loads(json.dumps(nb))  # in-memory copy to patch
    cells = nb['cells']
    assert [c.get('cell_type') for c in cells] == [c.get('cell_type') for c in nb2['cells']]

    code_ids = [i for i, c in enumerate(cells) if c.get('cell_type') == 'code']
    orig = {i: joined_source(cells[i]) for i in code_ids}

    # pass 1: every old must occur EXACTLY once across all code cells
    plan, report = [], []
    for (old, new), label, desc in zip(_PAIRS, _LABELS, _DESCS):
        hits = [(i, orig[i].count(old)) for i in code_ids if old in orig[i]]
        total = sum(n for _, n in hits)
        if total != 1:
            report.append((label, desc, False, f'old count={total} (cells {[(i, n) for i, n in hits]})'))
        else:
            plan.append((old, new, label, desc, hits[0][0]))
            report.append((label, desc, None, hits[0][0]))  # pending parse check

    # pass 2: apply replaces to the copy (builder semantics: str.replace on joined source)
    patched_cells = {}
    for old, new, label, desc, ci in plan:
        patched = nb2['cells'][ci]
        text = joined_source(patched)
        assert old in text
        text = text.replace(old, new)
        assert old not in text and text.count(new) == 1  # idempotence + landed exactly once
        if isinstance(patched['source'], str):
            patched['source'] = text
        else:
            patched['source'] = text.splitlines(True)
        patched_cells[ci] = text

    # pass 3: each patched cell must still parse
    parse = {}
    for ci, text in patched_cells.items():
        try:
            ast.parse(text)
            parse[ci] = True
        except SyntaxError as e:
            parse[ci] = f'SyntaxError: {e}'

    # pass 4: nothing outside the patched cells changed
    touched = sorted(patched_cells)
    assert all(joined_source(nb2['cells'][i]) == orig[i] for i in code_ids if i not in patched_cells)
    assert len(nb2['cells']) == len(cells)

    ok_all = True
    for (label, desc, status, info) in report:
        if status is None:
            p = parse[info]
            ok = p is True
            msg = f'cell {info} (index in notebook), replaced 1x, ast.parse {"OK" if ok else p}'
        else:
            ok, msg = False, info
        ok_all &= ok
        print(f'[{"OK" if ok else "FAIL"}] {label} — {desc}: {msg}')
    print(f'patched cells: {touched}; untouched cells byte-identical: True')
    print(f'wrote {OUT_PATH}: {"OK" if ok_all else "NOT written (FAIL)"}')
    if ok_all:
        with open(OUT_PATH, 'w', encoding='utf-8', newline='') as f:
            json.dump(nb2, f, ensure_ascii=False, indent=1)
    return 0 if ok_all else 1


if __name__ == '__main__':
    sys.exit(main())
