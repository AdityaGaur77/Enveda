"""Find every ICEBERG / GLACIER runner meta.json (device, pred_per_s, seconds)."""
import json
from pathlib import Path

rows = []
for root in (Path('work'), Path('kaggle'), Path('analysis')):
    if not root.is_dir():
        continue
    for p in root.rglob('*.meta.json'):
        try:
            j = json.loads(p.read_text(encoding='utf-8'))
        except Exception:
            continue
        if 'device' not in j:
            continue
        rows.append((str(p), j))

print(f'{len(rows)} meta files')
for p, j in sorted(rows):
    print(f"{j.get('device','?'):5} {str(j.get('seconds')):>8}s "
          f"pred={str(j.get('n_pred')):>6} t_pred={str(j.get('t_pred')):>7} "
          f"per_s={str(j.get('pred_per_s')):>7} mols={j.get('n_mols')} cands={j.get('n_cands')} "
          f"model={j.get('model','iceberg')} | {p}")
