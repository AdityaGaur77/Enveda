"""Build kaggle/nn480-rrk = kaggle/nn480-v2np + ONE RRK cell after the final layer (before the manifest / cleanup cells).

The cell embeds (base64, sha256-checked): analysis/rrk/rrk_lib.py, analysis/hardbench/vendor/rr_features.py (the 0.482
notebook's _RR8_FEATURES, verbatim), the LightGBM text model analysis/rrk/rrk_model.txt (zlib) and its feature list;
then the body analysis/rrk/rrk_cell_body.py verbatim. Nothing else changes (kernel id ditygr/casmi26-nn480-rrk, same
image / datasets / GPU).

python analysis/rrk/build_nb.py
"""
import base64
import copy
import hashlib
import json
import os
import zlib

ROOT = 'C:/Users/adity/Downloads/Enveda'
SRC = f'{ROOT}/kaggle/nn480-v2np'
DST = f'{ROOT}/kaggle/nn480-rrk'
SLUG = 'casmi26-nn480-rrk'
INSERT_AT = 27            # = nn480-probe26: after the credits markdown (26), before the manifest / cleanup cells


def sha(b):
    return hashlib.sha256(b).hexdigest()


def cell_source():
    lib = open(f'{ROOT}/analysis/rrk/rrk_lib.py', 'rb').read()
    rf = open(f'{ROOT}/analysis/hardbench/vendor/rr_features.py', 'rb').read()
    assert sha(rf) == 'aec9012e72324095308af81c1408aa36f6a44cb00f6d4389e87529a68329d176'
    model = open(f'{ROOT}/analysis/rrk/rrk_model.txt', 'rb').read().replace(b'\r\n', b'\n')
    assert sha(model) == json.load(open(f'{ROOT}/work/rrk/report.json'))['final_model']['sha256']
    feats = json.load(open(f'{ROOT}/analysis/rrk/rrk_features.json'))
    body = open(f'{ROOT}/analysis/rrk/rrk_cell_body.py', encoding='utf-8').read()
    head = [
        "# ditygr RRK: whole-order LightGBM isomer reranker (hardbench model c, feature-parity retrain) on the TOP 20 of",
        "# every molecule's final list; ranks 21-25 stay. Features are recomputed here for exactly those candidates with",
        "# the bench's own code (rrk_lib.py embedded below): sanpier best_validation + bgunshui v2 neural scores, RR8",
        "# fragment features (0.482 notebook rr_features.py + this notebook's frag_rescore.py), pool / PubChem popularity,",
        "# mass ppm, stock GLACIER on one [M+H]+ spectrum (merged CE, own process, GPU), list-relative copies.",
        "# Any feature failure for a molecule keeps its original order; any cell failure restores submission_orig.csv.",
        "# Offline: analysis/rrk (train_rrk.py, mock_run.py), work/rrk/report.json.",
        f"RRK_LIB_B64 = '{base64.b64encode(lib).decode()}'",
        f"RRK_LIB_SHA = '{sha(lib)}'",
        f"RRK_RF_B64 = '{base64.b64encode(rf).decode()}'",
        f"RRK_RF_SHA = '{sha(rf)}'",
        f"RRK_MODEL_Z = '{base64.b64encode(zlib.compress(model, 9)).decode()}'",
        f"RRK_MODEL_SHA = '{sha(model)}'",
        f"RRK_FEATS = {json.dumps(feats)}",
    ]
    return '\n'.join(head) + '\n' + body


def main():
    nb = json.load(open(f'{SRC}/casmi26-nn480-v2np.ipynb', encoding='utf-8'))
    out = copy.deepcopy(nb)
    cells = out['cells']
    assert ''.join(cells[26]['source']).startswith('## 8. Credits'), 'unexpected cell layout'
    assert 'run manifest' in ''.join(cells[27]['source'])
    t0 = ''.join(cells[0]['source']).split('\n')
    t0[0] = "# ditygr nn480-rrk: nn480-v2np + RRK top-20 reranker cell (hardbench model c, feature-parity retrain)"
    cells[0]['source'] = [l + '\n' for l in t0[:-1]] + [t0[-1]]
    src = cell_source()
    lines = src.split('\n')
    cell = dict(cell_type='code', execution_count=None, id='ditygr-rrk', metadata={}, outputs=[],
                source=[l + '\n' for l in lines[:-1]] + [lines[-1]])
    if 'id' not in cells[27]:
        cell.pop('id')
    cells.insert(INSERT_AT, cell)
    os.makedirs(DST, exist_ok=True)
    json.dump(out, open(f'{DST}/{SLUG}.ipynb', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    meta = json.load(open(f'{SRC}/kernel-metadata.json'))
    meta.update(id=f'ditygr/{SLUG}', title=SLUG.replace('-', ' '), code_file=f'{SLUG}.ipynb')
    json.dump(meta, open(f'{DST}/kernel-metadata.json', 'w'), indent=2)
    print('written', f'{DST}/{SLUG}.ipynb', 'cells', len(cells), 'RRK cell chars', len(src))


if __name__ == '__main__':
    main()
