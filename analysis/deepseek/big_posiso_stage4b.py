"""big_posiso step 4b: sanpier neural scorer (leak-free checkpoint) on the reached truths.

Candidate lists come from big_posiso_stage4b_cands.json (rdkit side). Scored with
ext/sanpier__casmi-spectrum-model-v1 best_validation_model.pt, the checkpoint that never saw the
hardbench molecules (all 2,932 hardbench keys are in work/mist_ft_ds/excluded_ik14.txt). CPU, no training.
"""
import os, sys, json, time, types, importlib.util
import torch
import numpy as np
import pandas as pd

ROOT = r'C:\Users\adity\Downloads\Enveda'
HB = os.path.join(ROOT, 'work', 'hardbench')
OUT = os.path.join(ROOT, 'analysis', 'deepseek', 'work')
BUNDLE = os.path.join(ROOT, 'ext', 'sanpier__casmi-spectrum-model-v1')


def load(ckpt):
    pk = types.ModuleType('_r1_neural'); pk.__path__ = [BUNDLE]; sys.modules['_r1_neural'] = pk
    for n in ('features', 'model'):
        sp = importlib.util.spec_from_file_location('_r1_neural.' + n, os.path.join(BUNDLE, n + '.py'))
        m = importlib.util.module_from_spec(sp); sys.modules[sp.name] = m; sp.loader.exec_module(m)
    feat, cfg = sys.modules['_r1_neural.features'], json.load(open(os.path.join(BUNDLE, 'config.json')))
    net = sys.modules['_r1_neural.model'].SpectrumCandidateModel(cfg)
    net.load_state_dict(torch.load(os.path.join(BUNDLE, ckpt), map_location='cpu', weights_only=True)['state_dict'])
    return feat, cfg, net.eval()


def rank_of(s, ti=0):
    s = np.asarray(s, float)
    if not np.isfinite(s[ti]):
        return None
    t = s[ti]
    return 1 + int((s > t).sum() + np.sum(np.delete(s, ti) == t))


@torch.inference_mode()
def main():
    feat, cfg, net = load('best_validation_model.pt')
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
    C = json.load(open(os.path.join(OUT, 'posiso_stage4b_cands.json')))
    Z = np.load(os.path.join(OUT, 'posiso_stage4b_fp.npz'), allow_pickle=True)
    fpmap = {str(s): v for s, v in zip(Z['smiles'], Z['fp'])}
    SP = pd.read_parquet(os.path.join(HB, 'bench_hard_spectra.parquet'))
    spec_by = {}
    for mid, g in SP.groupby('mid', sort=False):
        spec_by[mid] = [dict(mz=np.asarray(x, float), it=np.asarray(y, float), adduct=ad, prec=float(pr),
                             mode='positive' if mo == 'positive' else 'negative', ce_ev=ce)
                        for x, y, ad, pr, mo, ce in zip(g.mz.values, g.it.values, g.adduct.values,
                                                        g.prec.values, g['mode'].values, g.ce_ev.values)]
    fpc = {}
    rows, fail = [], 0
    t0 = time.time()
    for i, (mid, c) in enumerate(C.items()):
        rec = []
        for s in spec_by.get(mid, []):
            try:
                pk, n = feat.peaks(s['mz'], s['it'], s['prec'], cfg['max_peaks'])
                if n < cfg['min_peaks']:
                    continue
                mt, ad = feat.metadata(s['prec'], s['adduct'], s['mode'], s['ce_ev'])
                rec.append((pk, n, mt, ad))
            except (ValueError, TypeError):
                continue
        aug = c['aug']
        if not rec or len(aug) < 2:
            fail += 1
            continue
        F = []
        for sm in aug:
            if sm not in fpc:
                v = fpmap.get(sm)
                fpc[sm] = np.zeros(cfg['fp_bits'], np.float32) if v is None else v.astype(np.float32)
            F.append(fpc[sm])
        Ft = torch.tensor(np.stack(F), dtype=torch.float32)
        M = net.encode_molecules(Ft)
        Z, P = net.encode_spectra(torch.tensor(np.stack([x[0] for x in rec])),
                                  torch.tensor([x[1] for x in rec]),
                                  torch.tensor(np.stack([x[2] for x in rec])),
                                  torch.tensor(np.stack([x[3] for x in rec])))
        cos, fp = (Z @ M.T).numpy(), (P @ Ft.T / cfg['fp_bits']).numpy()
        sc = (cos / cfg['temperature'] + cfg['fp_score_weight'] * fp).mean(0)
        ns = len(c['sib'])
        rows.append(dict(mid=mid, stratum=c['stratum'], n_sib=ns, n_aug=len(aug),
                         rank_sib=rank_of(sc[:ns]), rank_aug=rank_of(sc)))
        if (i + 1) % 40 == 0:
            print(i + 1, '/', len(C), f'{time.time()-t0:.0f}s', flush=True)
    F = pd.DataFrame(rows)
    F.to_json(os.path.join(OUT, 'posiso_stage4_neural.json'), orient='records')
    print('n', len(F), 'fail', fail)
    print('rank_sib top1', round(100 * (F.rank_sib == 1).mean(), 2),
          'top3', round(100 * (F.rank_sib <= 3).mean(), 2), 'median', F.rank_sib.median())
    print('rank_aug top1', round(100 * (F.rank_aug == 1).mean(), 2),
          'top3', round(100 * (F.rank_aug <= 3).mean(), 2), 'median', F.rank_aug.median())
    for st in ('np', 'tims'):
        s = F[F.stratum == st]
        print(' ', st, 'n', len(s), 'sib top1', round(100 * (s.rank_sib == 1).mean(), 2),
              'aug top1', round(100 * (s.rank_aug == 1).mean(), 2),
              'aug top3', round(100 * (s.rank_aug <= 3).mean(), 2))
    print('done', f'{time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
