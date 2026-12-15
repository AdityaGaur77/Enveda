"""Score the isomer bench with the sanpier spectrum-candidate model (best_validation_model.pt).

Same arithmetic as analysis/r1bench/score_neural.py (cos/TEMPERATURE + FP_WEIGHT * fp, mean over spectra), but the
input is work/isobench/bench.json (the 1,475-molecule GNPS/Riken/MoNA/... isomer bench that lamleak/bench.json is
drawn from). Leak status: best_validation_model.pt was fitted on the MassSpecGym train split, so it has seen every
bench truth that is in that fold and no CLEAN truth; CLEAN = truth not in MSG at all, NOT_TRAIN = truth not in the
train fold. Rival candidates may have been seen (they are popular MSG structures) -> base scores for rivals are, if
anything, inflated, which makes the resulting base weaker than the deployed one (conservative).

Writes analysis/deepseek/work/strongbase/neural.json  {mid: {smiles: [cos, fp, score]}}.
"""
import importlib.util
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
B = ROOT / 'ext' / 'sanpier__casmi-spectrum-model-v1'
OUT = ROOT / 'analysis/deepseek/work/strongbase'


def load(ckpt='best_validation_model.pt', bundle=B):
    pk = types.ModuleType('_sb_neural')
    pk.__path__ = [str(B)]
    sys.modules['_sb_neural'] = pk
    for n in ('features', 'model'):
        sp = importlib.util.spec_from_file_location('_sb_neural.' + n, str(B / (n + '.py')))
        m = importlib.util.module_from_spec(sp)
        sys.modules[sp.name] = m
        sp.loader.exec_module(m)
    feat = sys.modules['_sb_neural.features']
    cfg = json.loads((B / 'config.json').read_text())
    net = sys.modules['_sb_neural.model'].SpectrumCandidateModel(cfg)
    sd = torch.load(str(bundle / ckpt), map_location='cpu', weights_only=True)['state_dict']
    net.load_state_dict(sd)
    return feat, cfg, net.eval()


@torch.inference_mode()
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    feat, cfg, net = load()
    torch.set_num_threads(max(1, (torch.get_num_threads())))
    bench = json.loads((ROOT / 'work/isobench/bench.json').read_text(encoding='utf-8'))
    out, fpc, t0, fail = {}, {}, time.time(), 0
    for i, m in enumerate(bench):
        rec = []
        for s in m['spectra']:
            try:
                pk, n = feat.peaks(s['mz'], s['it'], s['prec'], cfg['max_peaks'])
                if n < cfg['min_peaks']:
                    continue
                mt, ad = feat.metadata(s['prec'], s['adduct'], s['mode'], s.get('ce_ev') or [])
                rec.append((pk, n, mt, ad))
            except (ValueError, TypeError):
                continue
        cands = []
        for c in m['cands']:
            try:
                if c['smiles'] not in fpc:
                    fpc[c['smiles']] = feat.structure(c['smiles'], cfg['fp_bits'])[-1]
                cands.append(c)
            except (ValueError, TypeError):
                continue
        if not rec or len(cands) < 2:
            fail += 1
            continue
        F = torch.tensor(np.stack([fpc[c['smiles']] for c in cands]), dtype=torch.float32)
        M = net.encode_molecules(F)
        Z, P = net.encode_spectra(torch.tensor(np.stack([r[0] for r in rec])), torch.tensor([r[1] for r in rec]),
                                  torch.tensor(np.stack([r[2] for r in rec])), torch.tensor(np.stack([r[3] for r in rec])))
        cos, fp = (Z @ M.T).numpy(), (P @ F.T / cfg['fp_bits']).numpy()
        sc = cos / cfg['temperature'] + cfg['fp_score_weight'] * fp
        out[m['mid']] = {c['smiles']: [float(x), float(y), float(z)]
                         for c, x, y, z in zip(cands, cos.mean(0), fp.mean(0), sc.mean(0))}
        if (i + 1) % 200 == 0:
            print(i + 1, '/', len(bench), f'{time.time() - t0:.0f}s', flush=True)
    (OUT / 'neural.json').write_text(json.dumps(out), encoding='utf-8')
    print('scored', len(out), 'failed', fail, f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
