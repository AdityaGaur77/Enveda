"""Check the isobench spectra fields the sanpier feature builder needs, and neural.json coverage of cands."""
import json
from pathlib import Path

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
b = json.loads((ROOT / 'work/isobench/bench.json').read_text(encoding='utf-8'))
print('spectrum keys:', sorted(b[0]['spectra'][0].keys()))
for i, s in enumerate(b[0]['spectra'][:3]):
    print(i, {k: (v if not isinstance(v, list) else f'list[{len(v)}]') for k, v in s.items()})
print('n spectra', [len(m['spectra']) for m in b[:5]])
print('adducts', sorted({s.get('adduct') for m in b[:200] for s in m['spectra']}))
print('modes', sorted({s.get('mode') for m in b[:200] for s in m['spectra']}))
print('ce_ev sample', [s.get('ce_ev') for s in b[0]['spectra'][:3]])
print('cand count dist', sorted({len(m['cands']) for m in b[:200]}))
lam = json.loads((ROOT / 'analysis/deepseek/work/lamleak/bench.json').read_text(encoding='utf-8'))
lmid = {m['mid'] for m in lam}
print('lamleak mids', len(lmid), 'in isobench', sum(1 for m in b if m['mid'] in lmid))
# smiles identity: lamleak smis vs isobench cands
mm = {m['mid']: m for m in b}
hit = tot = 0
for m in lam[:200]:
    im = mm.get(m['mid'])
    if not im:
        continue
    cs = {c['smiles'] for c in im['cands']}
    for s in m['smis']:
        tot += 1
        hit += int(s in cs)
print(f'lamleak smiles present in isobench cand smiles: {hit}/{tot}')
