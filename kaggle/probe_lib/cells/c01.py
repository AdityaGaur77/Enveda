import os, sys, glob, time
import numpy as np, pandas as pd
T0 = time.time()
def find(pattern):
    hits = sorted(glob.glob(f'/kaggle/input/**/{pattern}', recursive=True), key=len)
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]
V4CODE = os.path.dirname(os.path.dirname(find('casmi26-v4b-models/**/casmi/engine.py')))
POOL_DIR = os.path.dirname(find('train_structs.parquet'))
COMP = os.path.dirname(find('test.parquet'))
sys.path.insert(0, V4CODE)
os.makedirs('work', exist_ok=True)
if not os.path.exists('work/train_structs.parquet'):
    os.symlink(os.path.join(POOL_DIR, 'train_structs.parquet'), 'work/train_structs.parquet')
from casmi.build import build_spec_cache
from casmi.library import Library, SearchCfg
from casmi import chem
build_spec_cache(os.path.join(COMP, 'train.parquet'), 'work')
L = Library('work')
print('library ready', f'{time.time()-T0:.0f}s')
