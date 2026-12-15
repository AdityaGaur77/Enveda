import pandas as pd, json, re, os, glob

d = pd.read_parquet('data/test.parquet')
print('rows', len(d))
print('mols', d.molecule_id.nunique())
print('cols', d.columns.tolist())
print('rows-per-mol', d.groupby('molecule_id').size().describe().to_dict())
print('adducts', d.adduct.value_counts().head(12).to_dict())
print('modes', d.mode.value_counts().to_dict() if 'mode' in d.columns else 'no mode col')

# GPU throughput from the smoke logs (same iceberg/glacier runners as p524 cell 40)
import statistics
ice_rates, gl_rates, ice_jobs, gl_cands = [], [], [], []
for f in glob.glob('work/klogs/**/submission_pipeline.log', recursive=True) + \
         glob.glob('kaggle/*/out/submission_pipeline.log') + \
         ['kaggle/nn480-ctrl/out/submission_pipeline.log']:
    try:
        txt = open(f, encoding='utf-8', errors='ignore').read()
    except Exception:
        continue
    for m in re.finditer(r'ICE meta (\{.*?\})\n', txt):
        try:
            o = json.loads(m.group(1))
        except Exception:
            continue
        if o.get('device') == 'cuda' and o.get('pred_per_s'):
            ice_rates.append(o['pred_per_s']); ice_jobs.append((o.get('n_pred', 0), o.get('n_mols_scored', 0)))
    for m in re.finditer(r'GL meta (\{.*?\})\n', txt):
        try:
            o = json.loads(m.group(1))
        except Exception:
            continue
        if o.get('device') == 'cuda' and o.get('pred_per_s'):
            gl_rates.append(o['pred_per_s']); gl_cands.append((o.get('n_pred', 0), o.get('n_mols_scored', 0)))

print('ICE gpu pred/s n=%d median=%.1f min=%.1f max=%.1f' % (len(ice_rates), statistics.median(ice_rates), min(ice_rates), max(ice_rates)))
print('GL  gpu pred/s n=%d median=%.1f min=%.1f max=%.1f' % (len(gl_rates), statistics.median(gl_rates), min(gl_rates), max(gl_rates)))
print('ICE jobs/mol', [(round(j/m, 1)) for j, m in ice_jobs[:6]])
print('GL  jobs/mol', [(round(j/m, 1)) for j, m in gl_cands[:6]])

# Load times fixed
for name, pat in [('ice', r'"t_load": ([\d.]+).*?"device": "cuda"'), ('gl', r'"t_load": ([\d.]+)')]:
    pass

# Extrapolation to full hidden test, assuming all M molecules have a scored same-formula group.
ir, gr = statistics.median(ice_rates), statistics.median(gl_rates)
ijpm = statistics.median([j/m for j, m in ice_jobs if m])
gjpm = statistics.median([j/m for j, m in gl_cands if m])
M = d.molecule_id.nunique()
for mols in [125, 250, 400]:
    ice_pred = mols * ijpm / ir
    gl_pred = mols * gjpm / gr
    print('MOL=%d: ice_pred=%.0fs (+25s load)=%.0fs; gl_pred=%.0fs (+18s)=%.0fs' % (
        mols, ice_pred, ice_pred + 25, gl_pred, gl_pred + 18))
print('budget: ICE/GL nominal 1500s each, sequential on one cuda device')
