"""Build an experiment notebook from a base cell folder with CFG overrides.

usage: python make_exp.py <name> [--base v30] [--push] KEY=VALUE [KEY=VALUE ...]
Creates kaggle/<name>/ (cells/, <name>.ipynb, kernel-metadata.json for ditygr/casmi26-<name>, T4x2 GPU).
VALUE is parsed as a Python literal. Every KEY must already exist in the base CFG dict (cell c02b.py).
"""
import ast
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
KAGGLE = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from nbcells import join  # noqa: E402

META_BASE = os.path.join(KAGGLE, 'base_v29', 'kernel-metadata.json')


def main(argv):
    name, base, push, sets = argv[0], 'v30', False, {}
    rest = argv[1:]
    while rest:
        a = rest.pop(0)
        if a == '--base':
            base = rest.pop(0)
        elif a == '--push':
            push = True
        else:
            k, v = a.split('=', 1)
            sets[k] = ast.literal_eval(v)
    out = os.path.join(KAGGLE, name)
    cells = os.path.join(out, 'cells')
    if os.path.exists(out):
        shutil.rmtree(out)
    shutil.copytree(os.path.join(KAGGLE, 'nb_src', base), cells)
    cfg_path = os.path.join(cells, 'c02b.py')
    src = open(cfg_path, encoding='utf-8').read()
    for k, v in sets.items():
        pat = re.compile(r'(\b' + re.escape(k) + r'=)([^,\n]+)')
        if len(pat.findall(src)) != 1:
            raise SystemExit(f'CFG key {k} not found exactly once in {cfg_path}')
        src = pat.sub(lambda m: m.group(1) + repr(v), src)
    src = src.replace('# ===== v30 experiment knobs', f'# ===== {name} (base {base}) knobs: {sets}\n# =====', 1)
    open(cfg_path, 'w', encoding='utf-8', newline='\n').write(src)
    slug = f'casmi26-{name}'
    nb = os.path.join(out, f'{slug}.ipynb')
    join(cells, nb)
    meta = json.load(open(META_BASE, encoding='utf-8'))
    if 'ditygr/casmi26-vendor-flags' not in meta['dataset_sources']:
        meta['dataset_sources'].append('ditygr/casmi26-vendor-flags')   # v34+ vendor flags (harmless for older bases)
    if base >= 'v72':                                                   # v72: RDKit 2025.03 for Python 3.13 (browser runs)
        meta['dataset_sources'] = sorted(set(meta['dataset_sources']) | {'ditygr/casmi26-rdkit2025-cp313'})
    if any('full1np' in str(v) for v in sets.values()):                 # v45: NP fine-tuned full1 = a kernel output
        meta['kernel_sources'] = sorted(set(meta.get('kernel_sources', [])) | {'ditygr/casmi26-ft-full1np'})
    ft = {f'ditygr/casmi26-glacier-{x}' for v in sets.values() for x in re.findall(r'casmi26-glacier-(ft[0-9a-z]*)/', str(v))}
    if ft:                                                              # v56+: fine-tuned GLACIER = kernel outputs
        meta['kernel_sources'] = sorted(set(meta.get('kernel_sources', [])) | ft)
    if any('casmi26-glacier-members/' in str(v) for v in sets.values()):  # members trained outside Kaggle kernels
        meta['dataset_sources'] = sorted(set(meta['dataset_sources']) | {'ditygr/casmi26-glacier-members'})
    if float(sets.get('MIST_LAM', 0) or 0) > 0 or float(sets.get('MIST_PC_LAM', 0) or 0) > 0:                         # v64: MIST encoder (MS-GPT release) dataset
        meta['dataset_sources'] = sorted(set(meta['dataset_sources']) | {'ditygr/casmi26-mist-nplib1'})
    if int(sets.get('NEWRK_MODE', 0) or 0) > 0:                         # v67: new engine-1 ranker dataset
        meta['dataset_sources'] = sorted(set(meta['dataset_sources']) | {'ditygr/casmi26-newranker'})
    if sets.get('ENG2_PLITE'):                                          # v73: PubChemLite CC0 + sergiomalv ChEBI/LMSD
        meta['dataset_sources'] = sorted(set(meta['dataset_sources']) | {
            'franciscoangulo/casmi26-pubchemlite-cc0-candidate-fingerprints', 'sergiomalv/casmi-chebi-lmsd-structures'})
    if sets.get('PC_P464'):                                             # v73: fold-safe FPNet fold0 of the public 0.464
        meta['dataset_sources'] = sorted(set(meta['dataset_sources']) | {'dmitriigluzdov/casmi26-fold-safe-fpnet'})
    if float(sets.get('CL1_W', 0) or 0) > 0:                            # v72: trained CL1 notebook output = a kernel source
        meta['kernel_sources'] = sorted(set(meta.get('kernel_sources', [])) | {'ditygr/casmi26-cl1'})
    meta.update(id=f'ditygr/{slug}', title=slug.replace('-', ' '), code_file=f'{slug}.ipynb',
                machine_shape='NvidiaTeslaT4X2', enable_gpu=True, enable_internet=False, is_private=True)
    json.dump(meta, open(os.path.join(out, 'kernel-metadata.json'), 'w', encoding='utf-8'), indent=2)
    print('built', out, 'overrides', sets)
    if push:
        r = subprocess.run(['kaggle', 'kernels', 'push', '-p', out], capture_output=True, text=True)
        print((r.stdout + r.stderr).strip().splitlines()[-1])


if __name__ == '__main__':
    main(sys.argv[1:])
