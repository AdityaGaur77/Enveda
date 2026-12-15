"""GLACIER scores on the isomer bench (CPU), reusing analysis/fiora/panel_glacier.py (stock checkpoint with the QTOF token,
ft2 best.pt with the 'Unknown' timsTOF slot; [M+H]+ spectra, mean CE). 'glacier' = raw mean of the two (the pipeline's
ensemble, without the ft2 last.pt member, which is not local).
Leak note: stock GLACIER is trained on MassSpecGym (GNPS / MoNA / MassBank / ...); trust GLACIER numbers mainly on
enveda-np-examples.

python analysis/isobench/glacier_bench.py [--limit N]  -> work/isobench/scores_glacier.json
"""
import argparse
import importlib.util
import json

import numpy as np

ROOT = r'C:/Users/adity/Downloads/Enveda'
spec = importlib.util.spec_from_file_location('panel_glacier', f'{ROOT}/analysis/fiora/panel_glacier.py')
PG = importlib.util.module_from_spec(spec); spec.loader.exec_module(PG)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--limit', type=int, default=0); a = ap.parse_args()
    bench = json.load(open(f'{ROOT}/work/isobench/bench.json'))
    if a.limit:
        bench = bench[:a.limit]
    out = {}
    for tag, (ck, instr) in PG.CKPTS.items():
        out[f'glacier_{tag}'] = PG.score_panel(PG.load(ck), instr, bench)
        PG.log(tag, 'molecules scored', sum(bool(v) for v in out[f'glacier_{tag}'].values()))
    ens = {}
    for m in bench:
        d = {}
        for s in {c['smiles'] for c in m['cands']}:
            v = [out[t][m['mid']].get(s) for t in out if m['mid'] in out[t]]
            v = [x for x in v if x is not None]
            if v:
                d[s] = float(np.mean(v))
        ens[m['mid']] = d
    out['glacier'] = ens
    name = 'scores_glacier.json' if not a.limit else 'glacier_test.json'
    json.dump(out, open(f'{ROOT}/work/isobench/{name}', 'w'))
    PG.log('done')


if __name__ == '__main__':
    main()
