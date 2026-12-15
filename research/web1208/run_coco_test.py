# local smoke test of analysis/deepseek/deep_cell.py (imported as a module so Windows spawn can pickle it)
import json, sys, time, os
import pandas as pd
R = 'C:/Users/adity/Downloads/Enveda'
W = R + '/work/co_test'
sys.path.insert(0, R + '/research/web1208')
import importlib; dc = importlib.import_module(os.environ.get('DPMOD', 'deep_cell_coco'))

def main():
    ev = pd.read_parquet(R + '/work/runlogs/p531s/frozen_candidate_evidence.parquet').sort_values(['molecule_id', 'baseline_rank'])
    L = ev.groupby('molecule_id').smiles.apply(list)
    L = L[L.str.len() >= 2]
    n = int(os.environ.get('DPN', '6'))
    pd.DataFrame(dict(molecule_id=L.index[:n], smiles=[';'.join(x) for x in L.iloc[:n]])).to_csv(W + '/submission.csv', index=False)
    nb = json.load(open(R + '/kaggle/p531s/casmi26-p531s.ipynb', encoding='utf8'))
    s41 = ''.join(nb['cells'][41]['source'])
    import pandas as _c2pd
    g = dict(_c2o=os, _c2pd=_c2pd)
    for name in ('_c2_chem', '_c2_libmax'):
        i = s41.index('def ' + name); j = s41.find('\ndef ', i + 5)
        exec(s41[i:j], g)
    g.update(IS_RERUN=True, NB_T0=time.time())
    dc.DP_WEAK_ONLY = False; dc.DP_WORKERS = int(os.environ.get('DPW', '1')); dc.DP_DEPTH = int(os.environ.get('DPD', '60'))
    roots = [R + '/ext/jnliang__casmi26-scorer-v7-crossphys', R + '/ext/jnliang__casmi26-scorer-v7-xinst',
             R + '/ext/jnliang__casmi26-scorer-v11-isomercross', R + '/ext/sanpier__casmi-spectrum-model-v1', R + '/analysis/deepseek/work/an_time_e2e/input',
             R + '/ext/dmitriigluzdov__casmi26-pubchem-popularity-prior', R + '/ext/ahmedberatozer__casmi26-v2-pool', R + '/ext/jnliang__casmi26-scorer-v10-fwdfrag']
    t0 = time.time()
    a = dc._dp_run(W, R + '/data', g, roots)
    print('secs', round(time.time() - t0, 1))
    print(json.dumps({k: v for k, v in a.items() if k != 'fired'}, default=str)[:1500])
    print(a.get('fired'))

if __name__ == '__main__':
    main()
