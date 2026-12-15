"""STACK step 1: NLC per-candidate scores for the 541 MSG-not-train bench molecules, cached.

Uses the Family-B NLC cell's own arithmetic, extracted verbatim from analysis/deepseek/nlc_patch_new.txt
(the NLC_ON/NLC_W/NLC_RANK1=False configuration measured in nlc.md), via exec of the cell head.

Writes analysis/deepseek/work/stack/nlc_scores.json  {mid: {"score": [...], "strength": f, "fired_pop": bool}}
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
OUT = ROOT / 'analysis/deepseek/work/stack'
OUT.mkdir(parents=True, exist_ok=True)

CELL = (ROOT / 'analysis/deepseek/nlc_patch_new.txt').read_text(encoding='utf-8')
head = CELL[:CELL.index('def _nlc_apply')]
NS: dict = {}
exec(compile(head, 'nlc_cell', 'exec'), NS)
NS['NLC_RANK1'] = False
NS['NLC_W'] = 1.0


def main():
    mols = json.loads((ROOT / 'analysis/deepseek/work/lamleak/bench.json').read_text(encoding='utf-8'))
    isob = {m['mid']: m for m in json.loads((ROOT / 'work/isobench/bench.json').read_text(encoding='utf-8'))}
    sel = [m for m in mols if not m['truth_in_msg_train']]
    print('not-train molecules', len(sel), flush=True)

    out = {}
    for k, m in enumerate(sel):
        rows = [dict(adduct=s['adduct'], precursor_mz=s['prec'], ms2_mzs=s['mz'],
                     ms2_normalized_intensities=s['it']) for s in isob[m['mid']]['spectra']]
        specs = NS['_nlc_spectra'](pd.DataFrame(rows))
        rec = dict(score=None, strength=0.0, fired_pop=False)
        if specs:
            score, strength = NS['nlc_scores'](specs, m['smis'])
            if score is not None:
                rec['score'] = [float(x) for x in score]
                rec['strength'] = float(strength)
                NS['NLC_W'] = 1.0
                L = list(m['smis'])
                M, _ = NS['nlc_rerank'](L, score, strength, False)
                rec['fired_pop'] = M != L
        out[m['mid']] = rec
        if k % 25 == 0:
            print(f'  {k}/{len(sel)}  fired so far {sum(1 for v in out.values() if v["fired_pop"])}', flush=True)

    (OUT / 'nlc_scores.json').write_text(json.dumps(out), encoding='utf-8')
    n_f = sum(1 for v in out.values() if v['score'] is not None)
    n_fire = sum(1 for v in out.values() if v['fired_pop'])
    print(f'scored {n_f}/{len(sel)}; fired on pop order {n_fire}/{len(sel)}')
    print('wrote', OUT / 'nlc_scores.json')


if __name__ == '__main__':
    main()
