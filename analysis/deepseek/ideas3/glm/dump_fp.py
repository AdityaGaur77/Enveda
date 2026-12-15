"""Dump raw spectrum/candidate embeddings for bench_npc (one forward pass).

Saves per molecule: per-row cos/fp vs candidates, predicted fingerprint logits P (rows x 2048),
candidate Morgan bits F (n_c x 2048), row metadata (peak counts, precursor ppm vs annotated adduct).
Everything else (fp readout variants, row aggregation, judge protocol) runs offline from this pickle.

python analysis/deepseek/ideas3/glm/dump_fp.py  ->  analysis/deepseek/ideas3/glm/dump_npc.pkl
"""
import importlib.util, json, os, pickle, re, sys, time, types

import numpy as np
import torch

ROOT = r'C:/Users/adity/Downloads/Enveda'
B = f'{ROOT}/ext/sanpier__casmi-spectrum-model-v1'
OUT = f'{ROOT}/analysis/deepseek/ideas3/glm/dump_npc.pkl'
PROTON = 1.007276466621
NEU = {'[M+H]+': 0.0, '[M-H]-': 0.0, '[M+Na]+': 22.98976928 - 1.00782503223,
       '[M+K]+': 38.96370649 - 1.00782503223, '[M+NH4]+': 18.034374 - 1.00782503223,
       '[M+Cl]-': 34.96885268 + 1.00782503223, '[M+FA-H]-': 46.005479 - 1.00782503223,
       '[M+H-H2O]+': 1.00782503223 - 2 * 15.99491461957 - 2 * 1.00782503223}


def load():
    pk = types.ModuleType('_r1_neural'); pk.__path__ = [B]; sys.modules['_r1_neural'] = pk
    for n in ('features', 'model'):
        sp = importlib.util.spec_from_file_location('_r1_neural.' + n, os.path.join(B, n + '.py'))
        m = importlib.util.module_from_spec(sp); sys.modules[sp.name] = m; sp.loader.exec_module(m)
    feat, cfg = sys.modules['_r1_neural.features'], json.load(open(os.path.join(B, 'config.json')))
    net = sys.modules['_r1_neural.model'].SpectrumCandidateModel(cfg)
    net.load_state_dict(torch.load(os.path.join(B, 'best_validation_model.pt'), map_location='cpu', weights_only=True)['state_dict'])
    return feat, cfg, net.eval()


@torch.inference_mode()
def main():
    feat, cfg, net = load()
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
    bench = json.load(open(f'{ROOT}/work/r1bench/bench_npc.json'))
    ref = json.load(open(f'{ROOT}/work/r1bench/scores_neural_best_validation_model_npc.json'))
    out, fpc, t0, maxdiff = {}, {}, time.time(), 0.0
    for i, m in enumerate(bench):
        rec, rmeta = [], []
        for s in m['spectra']:
            try:
                pk, n = feat.peaks(s['mz'], s['it'], s['prec'], cfg['max_peaks'])
                if n < cfg['min_peaks']:
                    continue
                mt, ad = feat.metadata(s['prec'], s['adduct'], s['mode'], s['ce_ev'])
                rec.append((pk, n, mt, ad))
                raw_mz = s['mz'] if isinstance(s['mz'], list) else json.loads(s['mz'])
                rmeta.append(dict(n=n, n_raw=len(raw_mz), prec=float(s['prec']), adduct=s.get('adduct'),
                                  ppm=(float(s['prec']) - (m['mass'] + NEU.get(s.get('adduct'), np.nan)
                                       + (PROTON if s.get('adduct') == '[M+H]+' else -PROTON if s.get('adduct') == '[M-H]-' else 0.0)))
                                      / float(s['prec']) * 1e6 if s.get('adduct') in NEU else np.nan))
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
            continue
        F = torch.tensor(np.stack([fpc[c['smiles']] for c in cands]), dtype=torch.float32)
        M = net.encode_molecules(F)
        Z, P = net.encode_spectra(torch.tensor(np.stack([r[0] for r in rec])), torch.tensor([r[1] for r in rec]),
                                  torch.tensor(np.stack([r[2] for r in rec])), torch.tensor([r[3] for r in rec]))
        cos_raw, fp_raw = (Z @ M.T).numpy(), (P @ F.T / cfg['fp_bits']).numpy()
        sc_raw = cos_raw / cfg['temperature'] + cfg['fp_score_weight'] * fp_raw
        # reproduction check against the shipped row-mean scores
        if m['mid'] in ref:
            k = [c['key'] for c in cands]
            old = np.array([ref[m['mid']][key] for key in k])
            new = np.stack([cos_raw.mean(0), fp_raw.mean(0), sc_raw.mean(0)], 1)
            maxdiff = max(maxdiff, float(np.abs(old - new).max()))
        out[m['mid']] = dict(keys=[c['key'] for c in cands], smiles=[c['smiles'] for c in cands],
                             y=np.array([int(c['truth']) for c in cands], np.int8),
                             pop=np.array([c['pop'] for c in cands], np.float64),
                             cos_raw=cos_raw.astype(np.float32), fp_raw=fp_raw.astype(np.float32),
                             P=P.numpy().astype(np.float32), F=F.numpy().astype(np.uint8),
                             rows=rmeta)
        if (i + 1) % 100 == 0:
            print(i + 1, '/', len(bench), f'{time.time() - t0:.0f}s', flush=True)
    with open(OUT, 'wb') as f:
        pickle.dump(dict(mols=out, temperature=cfg['temperature'], fpw=cfg['fp_score_weight'], fp_bits=cfg['fp_bits']), f, protocol=4)
    print('dumped', len(out), 'molecules; max |repro diff| vs shipped scores =', maxdiff, f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
