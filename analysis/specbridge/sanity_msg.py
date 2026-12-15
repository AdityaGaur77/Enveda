"""Implementation check: in-batch retrieval on SpecBridge's own MassSpecGym MGF (train fold = seen, test fold = unseen).
One spectrum per molecule, N molecules, candidates = the N truth SMILES (as written in the MGF and RDKit-canonical).

work/fiora_venv/Scripts/python.exe -I analysis/specbridge/sanity_msg.py --ckpt ... --chemberta ... --mgf ... [--n 300]
"""
import argparse
import importlib.util
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt'); ap.add_argument('--chemberta'); ap.add_argument('--mgf')
    ap.add_argument('--n', type=int, default=300); ap.add_argument('--max-peaks', type=int, default=128)
    a = ap.parse_args()
    torch.set_num_threads(12)
    sys.path.insert(0, HERE)
    import score_specbridge as S
    M = S._mod()
    sd, _ = S.load_sd(a.ckpt)
    net = M.SpecBridge(sd).eval(); cb = M.ChemBERTa(a.chemberta, sd)
    recs = {'train': {}, 'test': {}}
    hd, pk = {}, []
    with open(a.mgf, encoding='utf8') as f:
        for line in f:
            line = line.strip()
            if line == 'BEGIN IONS':
                hd, pk = {}, []
            elif line == 'END IONS':
                fo = hd.get('FOLD')
                if fo in recs and len(recs[fo]) < a.n and hd['INCHIKEY'] not in recs[fo] and len(pk) >= 3:
                    recs[fo][hd['INCHIKEY']] = (hd['SMILES'], np.array(pk, np.float32))
                if all(len(v) >= a.n for v in recs.values()):
                    break
            elif '=' in line:
                k, v = line.split('=', 1); hd[k] = v
            elif line:
                pk.append([float(x) for x in line.split()[:2]])
    for fo, R in recs.items():
        smi = [v[0] for v in R.values()]
        Q = torch.stack([net.query(torch.from_numpy(S.peaks_of({'mz': v[1][:, 0], 'it': v[1][:, 1]}, a.max_peaks)).unsqueeze(0))[0]
                         for v in R.values()])
        for st, cs in (('raw', smi), ('aromatic', [S.canon(s, False) for s in smi]), ('kekule', [S.canon(s, True) for s in smi])):
            sim = (Q @ cb.embed(cs).T).numpy()
            rk = (sim > np.diag(sim)[:, None]).sum(1) + 1
            print(f'{fo:5s} {st:8s} n={len(cs)} top1 {np.mean(rk == 1):.3f} mrr {np.mean(1 / rk):.3f} (random mrr {np.mean(1 / np.arange(1, len(cs) + 1)):.3f})', flush=True)


if __name__ == '__main__':
    main()
