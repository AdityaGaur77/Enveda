"""Second neural score for the hard bench: our control model (work/synth_results/A/out_scontrol, same recipe and seed
as the bgunshui model, trained with the sanpier holdout held out -> clean here). Same math as the neural stage of
build_bench.py, on the capped candidate lists only (the cap stays the sanpier proxy order).

Adds to work/hardbench/: nn_ctrl, nn_ctrl_cos, nn_ctrl_fp (bench_hard.parquet, mean over spectra) and the per-spectrum
columns of the same names (bench_hard_spec.parquet). Code + config: sanpier kit (control's model.py / features.py /
config_used.json are byte-identical; checked), weights: control best_validation_model.pt.

python analysis/hardbench/score_control.py
"""
import json
import time

import numpy as np
import pandas as pd
import torch

import build_bench as bb

CTRL = 'C:/Users/adity/Downloads/Enveda/work/synth_results/A/out_scontrol'


@torch.inference_mode()
def main():
    mods = bb.san_mod()
    feat, cfg = mods['features'], json.load(open(f'{CTRL}/config_used.json'))
    net = mods['model'].SpectrumCandidateModel(cfg)
    net.load_state_dict(torch.load(f'{CTRL}/best_validation_model.pt', map_location='cpu', weights_only=True)['state_dict'])
    net.eval(); torch.set_num_threads(14)
    C = pd.read_parquet(f'{bb.OUT}/bench_hard.parquet')
    S = pd.read_parquet(f'{bb.OUT}/bench_hard_spectra.parquet')
    SP = pd.read_parquet(f'{bb.OUT}/bench_hard_spec.parquet')
    st = np.load(f'{bb.TMP}/struct.npz', allow_pickle=False)
    pos = {int(p): i for i, p in enumerate(st['pids'])}
    Sg = {m: g for m, g in S.groupby('mid', sort=False)}
    mean_rows, spec_rows, t0 = [], [], time.time()
    for i, (mid, g) in enumerate(C.groupby('mid', sort=False)):
        rec, sidx = [], []
        for r in Sg[mid].itertuples():
            try:
                pk, n = feat.peaks(r.mz, r.it, r.prec, cfg['max_peaks'])
                if n < cfg['min_peaks']:
                    continue
                mt, ad = feat.metadata(r.prec, bb.SAN_ADDUCT.get(r.adduct, r.adduct), r.mode, r.ce_ev)
                rec.append((pk, n, mt, ad)); sidx.append(r.spec)
            except (ValueError, TypeError):
                continue
        pids = g.pid.values
        F = torch.tensor(np.unpackbits(st['fp'][[pos[p] for p in pids]], axis=1).astype(np.float32))
        Mz = net.encode_molecules(F)
        Z, Pp = net.encode_spectra(torch.tensor(np.stack([r[0] for r in rec])), torch.tensor([r[1] for r in rec]),
                                   torch.tensor(np.stack([r[2] for r in rec])), torch.tensor([r[3] for r in rec]))
        cos, fp = (Z @ Mz.T).numpy(), (Pp @ F.T / cfg['fp_bits']).numpy()
        sc = cos / cfg['temperature'] + cfg['fp_score_weight'] * fp
        for j, p in enumerate(pids):
            mean_rows.append((mid, int(p), float(sc[:, j].mean()), float(cos[:, j].mean()), float(fp[:, j].mean())))
        for si, s_ in enumerate(sidx):
            for j, p in enumerate(pids):
                spec_rows.append((mid, int(p), int(s_), float(sc[si, j]), float(cos[si, j]), float(fp[si, j])))
        if (i + 1) % 500 == 0:
            bb.log(f'  control {i + 1} {time.time() - t0:.0f}s')
    cols = ['nn_ctrl', 'nn_ctrl_cos', 'nn_ctrl_fp']
    A = pd.DataFrame(mean_rows, columns=['mid', 'pid'] + cols)
    B = pd.DataFrame(spec_rows, columns=['mid', 'pid', 'spec'] + cols)
    C = C.drop(columns=[c for c in cols if c in C]).merge(A, on=['mid', 'pid'], how='left')
    SP = SP.drop(columns=[c for c in cols if c in SP]).merge(B, on=['mid', 'pid', 'spec'], how='left')
    assert C.nn_ctrl.notna().all()
    C.to_parquet(f'{bb.OUT}/bench_hard.parquet', index=False)
    SP.to_parquet(f'{bb.OUT}/bench_hard_spec.parquet', index=False)
    r = np.corrcoef(C.nn, C.nn_ctrl)[0, 1]
    bb.log('control scored', len(A), 'rows | corr(nn, nn_ctrl)', round(float(r), 3), f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
