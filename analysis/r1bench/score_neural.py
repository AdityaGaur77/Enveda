"""Score the rank-1 bench with the sanpier spectrum-candidate model (same math as the p464 NEURAL cell).

--model best_validation_model.pt : never saw the bench molecules (clean)
--model final_model.pt           : saw them (leaky reference: shows how much a leak inflates the bench)

python analysis/r1bench/score_neural.py --model best_validation_model.pt -> work/r1bench/scores_neural_best_validation_model.json
   {mid: {candidate key: [cos mean, fp mean, score mean]}}
"""
import argparse
import importlib.util
import json
import os
import sys
import time
import types

import numpy as np
import torch

ROOT = r'C:/Users/adity/Downloads/Enveda'
B = f'{ROOT}/ext/sanpier__casmi-spectrum-model-v1'
OUT = f'{ROOT}/work/r1bench'


def load(ckpt, bundle=B):
    """Code + config from the sanpier kit; weights from `bundle` (our retrained models share the kit architecture)."""
    pk = types.ModuleType('_r1_neural'); pk.__path__ = [B]; sys.modules['_r1_neural'] = pk
    for n in ('features', 'model'):
        sp = importlib.util.spec_from_file_location('_r1_neural.' + n, os.path.join(B, n + '.py'))
        m = importlib.util.module_from_spec(sp); sys.modules[sp.name] = m; sp.loader.exec_module(m)
    feat, cfg = sys.modules['_r1_neural.features'], json.load(open(os.path.join(B, 'config.json')))
    net = sys.modules['_r1_neural.model'].SpectrumCandidateModel(cfg)
    net.load_state_dict(torch.load(os.path.join(bundle, ckpt), map_location='cpu', weights_only=True)['state_dict'])
    return feat, cfg, net.eval()


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='best_validation_model.pt')
    ap.add_argument('--bench', default='bench')                # bench | bench_mix | bench_np | bench_npc
    ap.add_argument('--bundle', default=B, help='folder holding the checkpoint (e.g. work/synth_results/A/out_scontrol)')
    ap.add_argument('--name', default=None, help='output tag (default: the checkpoint name)')
    a = ap.parse_args()
    feat, cfg, net = load(a.model, a.bundle)
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
    bench = json.load(open(f'{OUT}/{a.bench}.json'))
    out, fpc, t0, fail = {}, {}, time.time(), 0
    for i, m in enumerate(bench):
        rec = []
        for s in m['spectra']:
            try:
                pk, n = feat.peaks(s['mz'], s['it'], s['prec'], cfg['max_peaks'])
                if n < cfg['min_peaks']:
                    continue
                mt, ad = feat.metadata(s['prec'], s['adduct'], s['mode'], s['ce_ev'])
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
                                  torch.tensor(np.stack([r[2] for r in rec])), torch.tensor([r[3] for r in rec]))
        cos, fp = (Z @ M.T).numpy(), (P @ F.T / cfg['fp_bits']).numpy()
        sc = cos / cfg['temperature'] + cfg['fp_score_weight'] * fp
        out[m['mid']] = {c['key']: [float(x), float(y), float(z)] for c, x, y, z in zip(cands, cos.mean(0), fp.mean(0), sc.mean(0))}
        if (i + 1) % 250 == 0:
            print(i + 1, '/', len(bench), f'{time.time() - t0:.0f}s', flush=True)
    name = a.name or os.path.splitext(a.model)[0]
    tag = '' if a.bench == 'bench' else a.bench.replace('bench', '')
    json.dump(out, open(f'{OUT}/scores_neural_{name}{tag}.json', 'w'))
    print('scored', len(out), 'failed', fail, f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
