"""Which populations do the cached NLC scores cover, and do isobench / lamleak smiles align?"""
import json
from pathlib import Path

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
D = ROOT / 'analysis/deepseek/work'
nlc = json.loads((D / 'stack/nlc_scores.json').read_text(encoding='utf-8'))
lam = json.loads((D / 'lamleak/bench.json').read_text(encoding='utf-8'))
iso = {m['mid']: m for m in json.loads((ROOT / 'work/isobench/bench.json').read_text(encoding='utf-8'))}
nn = json.loads((D / 'strongbase/neural.json').read_text(encoding='utf-8')) if (D / 'strongbase/neural.json').exists() else {}

clean = {m['mid'] for m in lam if not m['truth_in_msg']}
nottr = {m['mid'] for m in lam if not m['truth_in_msg_train']}
print('nlc mids', len(nlc))
print('  of which CLEAN', len(set(nlc) & clean), '/', len(clean))
print('  of which NOT_TRAIN', len(set(nlc) & nottr), '/', len(nottr))
print('  is nlc exactly NOT_TRAIN?', set(nlc) == nottr, ' subset', set(nlc) <= nottr)
print('lam mids', len(lam), 'iso mids', len(iso), 'both', len(set(m['mid'] for m in lam) & set(iso)))
print('neural mids', len(nn))

# smiles alignment between lamleak bench and isobench cands
both = [m for m in lam if m['mid'] in iso]
hit = tot = 0
for m in both[:400]:
    s = set(iso[m['mid']]['cands'][0].keys()) if False else None
    cs = {c['smiles'] for c in iso[m['mid']]['cands']}
    hit += sum(1 for x in m['smis'] if x in cs)
    tot += len(m['smis'])
print(f'lamleak smiles found in isobench cands: {hit}/{tot} = {hit/tot:.4f}')

if nn:
    a = b = 0
    for m in both[:400]:
        nm = nn.get(m['mid'], {})
        a += sum(1 for x in m['smis'] if x in nm)
        b += len(m['smis'])
    print(f'neural coverage of lamleak smiles: {a}/{b} = {a/b:.4f}')
print('cand counts (isobench):', sorted({len(m['cands']) for m in iso.values()}))
