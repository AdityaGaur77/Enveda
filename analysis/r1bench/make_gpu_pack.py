"""GPU pack for an OFF-KAGGLE run: GLACIER fine-tune v2 (kaggle/glacier_ft2/glacier_ft2.py, unchanged recipe) on data
WITHOUT the sanpier 10% molecular holdout, so the result can be measured on the clean rank-1 bench
(analysis/r1bench, stock GLACIER ~0.64 top-1). Our old ft2 trained on 15,350 holdout structures.

python analysis/r1bench/make_gpu_pack.py   -> work/gpu_pack/glacier_ft2_clean.zip
Run (Linux, Python 3.12, CUDA torch installed):  unzip glacier_ft2_clean.zip && cd glacier_ft2_clean && bash run.sh
Bring back: glacier_ft2_clean/work/ft_out/ (best.pt, last.pt, metrics.json) and run.log.
"""
import os
import shutil

import pandas as pd

ROOT = r'C:/Users/adity/Downloads/Enveda'
SRC = f'{ROOT}/work/glacier_ft_data2'
PACK = f'{ROOT}/work/gpu_pack/glacier_ft2_clean'

RUN_SH = """#!/bin/bash
# GLACIER ft2 recipe on holdout-free data. Needs: Linux, Python 3.12, CUDA PyTorch (Colab / cloud GPU image).
# Time budget is 5 h of training (CFG TRAIN_MIN in the script). Output: work/ft_out/best.pt, last.pt, metrics.json
set -e
cd "$(dirname "$0")"
python -c "import sys, torch; assert sys.version_info[:2] == (3, 12), sys.version; assert torch.cuda.is_available(), 'no GPU'; print('ok', torch.__version__, torch.cuda.get_device_name(0))"
pip install -q pandas pyarrow numpy
# usage: bash run.sh [A|B|C]   A = ft2 recipe 5 h, B = ft2b recipe 5 h (seed 1, lr 4e-5), C = ft2 recipe 9 h
V=${1:-A}
GLFT_SMOKE=0 GLFT_VARIANT=$V GLFT_INPUT="$PWD/input" GLFT_WORK="$PWD/work_$V" python glacier_ft2_clean.py 2>&1 | tee run_$V.log
echo "DONE. Send back: work_$V/ft_out/ and run_$V.log"
"""


def main():
    if os.path.exists(PACK):
        shutil.rmtree(PACK)
    os.makedirs(f'{PACK}/input/data')
    st = pd.read_parquet(f'{ROOT}/work/cache/train_structs.parquet', columns=['sid', 'inchikey14']).set_index('sid').inchikey14
    mo = pd.read_parquet(f'{ROOT}/ext/sanpier__casmi-spectrum-model-v1/molecules.parquet', columns=['key', 'split'])
    hold = set(mo.key[mo.split == 'validation'])
    t = pd.read_parquet(f'{SRC}/train_items.parquet')
    drop = t.sid.map(st).isin(hold)
    t = t[~drop].reset_index(drop=True)
    print('dropped holdout rows', int(drop.sum()), '| kept', len(t), t.split.value_counts().to_dict())
    t.to_parquet(f'{PACK}/input/data/train_items.parquet')
    for f in ('decoys.parquet', 'magma.parquet', 'magma_test.parquet', 'np_score.parquet', 'panel_eval.json'):
        shutil.copy(f'{SRC}/{f}', f'{PACK}/input/data/{f}')
    for name in ('ahmedberatozer__casmi26-glacier', 'ahmedberatozer__casmi26-iceberg'):
        shutil.copytree(f'{ROOT}/ext/{name}', f'{PACK}/input/{name}', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy(f'{ROOT}/kaggle/glacier_ft2_clean/glacier_ft2_clean.py', f'{PACK}/glacier_ft2_clean.py')
    with open(f'{PACK}/run.sh', 'w', newline='\n') as f:
        f.write(RUN_SH)
    z = shutil.make_archive(PACK, 'zip', os.path.dirname(PACK), os.path.basename(PACK))
    print('pack', z, f'{os.path.getsize(z) / 1e6:.0f} MB')


if __name__ == '__main__':
    main()
