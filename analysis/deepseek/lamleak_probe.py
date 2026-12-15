"""Inspect ext/massspecgym/MassSpecGym.tsv: encoding, header, size, fold values."""
from pathlib import Path

p = Path('ext/massspecgym/MassSpecGym.tsv')
print('size', p.stat().st_size)
raw = p.read_bytes()[:600]
print('first bytes:', raw[:300])
for enc in ('utf-8', 'utf-8-sig', 'utf-16', 'cp1252', 'latin-1'):
    try:
        txt = p.read_text(encoding=enc)
        lines = txt.splitlines()
        print(f'{enc}: OK, {len(lines)} lines, header={lines[0][:300]}')
        break
    except Exception as e:
        print(enc, 'fail', type(e).__name__)
