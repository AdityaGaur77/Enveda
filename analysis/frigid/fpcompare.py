"""Fingerprint predictors vs truth on clean hardbench NP molecules (Morgan r2, 4096 bits = what FRIGID conditions on).
MIST msg_aug (positive spectra, subformula-annotated, mean over spectra) vs sanpier best_validation_model fp_head
(Morgan r2 2048 logits; all hb molecules are in its 10% validation holdout; mapped to 4096 by folding:
bit j of 4096 -> logit[j % 2048]) vs blend (mean of probabilities).
Thresholds are tuned on TUNE molecules (clean hb not in the FRIGID eval set) by mean Tanimoto, then applied to EVAL.
work/frigid/venv/Scripts/python.exe -I -X utf8 analysis/frigid/fpcompare.py [--n-tune 150]
Out: work/frigid/fp_preds.npz (per-mid binary fps for each predictor), work/frigid/fpcompare.json"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
import torch

ROOT = 'C:/Users/adity/Downloads/Enveda'
W = f'{ROOT}/work/frigid'
SP = f'{ROOT}/ext/sanpier__casmi-spectrum-model-v1'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_frigid as R  # noqa: E402  (MIST loader/featurizer, safe loading)
sys.path.insert(0, SP)
from features import peaks, metadata  # noqa: E402
from model import SpectrumCandidateModel  # noqa: E402
from rdkit import Chem  # noqa: E402
from rdkit.Chem import rdFingerprintGenerator  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)


def tani(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


@torch.no_grad()
def sanpier_logits(model, cfg, specs):
    recs = []
    for s in specs:
        try:
            p, n = peaks(s['mz'], s['it'], s['prec'], cfg['max_peaks'])
        except ValueError:
            continue
        m, a = metadata(s['prec'], s['adduct'], s['mode'], s['ce'])
        recs.append((p, n, m, a))
    if not recs:
        return None
    t = [torch.as_tensor(np.array([r[j] for r in recs])) for j in range(4)]
    _, lg = model.encode_spectra(t[0].float(), t[1].long(), t[2].float(), t[3].long())
    return lg.mean(0).numpy()  # mean of logits over spectra (inference.py averages the same head output)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n-tune', type=int, default=150); a = ap.parse_args()
    torch.set_num_threads(16)
    A = pd.read_parquet(f'{W}/mols_all.parquet').drop_duplicates('mid')
    ev = [json.loads(l)['mid'] for l in open(f'{W}/gen_mist.jsonl', encoding='utf8')]
    ev = [m for m in ev if m.startswith('hb:')]
    H = A[(A.set == 'hb') & (A.heavy <= 40)]
    tune = H[~H.mid.isin(ev)].sample(n=a.n_tune, random_state=1).mid.tolist()
    mids = ev + tune
    S = pd.read_parquet(f'{ROOT}/work/hardbench/bench_hard_spectra.parquet')
    S = S[S.mid.isin(set(mids))]
    cfg = json.loads(open(f'{SP}/config.json').read())
    sm = SpectrumCandidateModel(cfg)
    sm.load_state_dict(torch.load(f'{SP}/best_validation_model.pt', map_location='cpu', weights_only=True)['state_dict'])
    sm.eval()
    mist = R.load_mist(f'{W}/dl/mist_msg_aug.ckpt')
    Mi = A.set_index('mid')
    rows, P = [], {}
    for mid in mids:
        r = Mi.loc[mid]
        g = S[S.mid == mid]
        specs = [dict(mz=np.asarray(x.mz, float), it=np.asarray(x.it, float), prec=x.prec, adduct=x.adduct, mode=x.mode,
                      ce=x.ce_ev if x.ce_ev is not None else x.ce) for x in g.itertuples()]
        pos = [s for s in specs if s['adduct'] in R.ADDUCT][:8]
        pm, _ = R.mist_fp(mist, r.formula, pos) if pos else (None, 0)
        lg = sanpier_logits(sm, cfg, specs)
        if pm is None or lg is None:
            continue
        ps = 1 / (1 + np.exp(-lg))
        ps4 = ps[np.arange(4096) % 2048]
        truth = GEN.GetFingerprintAsNumPy(Chem.MolFromSmiles(r.smiles)).astype(bool)
        P[mid] = dict(mist=pm, sanpier=ps4, blend=(pm + ps4) / 2, truth=truth)
        rows.append(dict(mid=mid, part='eval' if mid in ev else 'tune'))
    D = pd.DataFrame(rows)
    rep = {'n_eval': int((D.part == 'eval').sum()), 'n_tune': int((D.part == 'tune').sum())}
    grid = np.round(np.arange(0.05, 0.96, 0.025), 3)
    out = {}
    for k in ('mist', 'sanpier', 'blend'):
        tm = D[D.part == 'tune'].mid
        best = max(grid, key=lambda t: np.mean([tani(P[m][k] >= t, P[m]['truth']) for m in tm]))
        em = D[D.part == 'eval'].mid
        tv = [tani(P[m][k] >= best, P[m]['truth']) for m in em]
        auc = [roc_auc_score(P[m]['truth'], P[m][k]) for m in em if 0 < P[m]['truth'].sum() < 4096]
        rep[k] = dict(threshold=float(best), tanimoto_eval=round(float(np.mean(tv)), 3), auc_eval=round(float(np.mean(auc)), 3),
                      tanimoto_mist_default_0187=round(float(np.mean([tani(P[m][k] >= 0.187, P[m]['truth']) for m in em])), 3))
        for m in em:
            out[f'{k}|{m}'] = (P[m][k] >= best).astype(np.uint8)
    rep['native2048'] = native2048(P, D[D.part == 'eval'].mid)
    np.savez_compressed(f'{W}/fp_preds.npz', **out)
    json.dump(rep, open(f'{W}/fpcompare.json', 'w'), indent=1)
    print(json.dumps(rep, indent=1))



def native2048(P, mids):
    """Fair check in sanpier's own space: MIST folded to 2048 (max of bit pair) vs sanpier native, AUC + best-threshold Tanimoto."""
    res = {}
    for k in ('mist', 'sanpier'):
        au, tv = [], []
        for m in mids:
            p = P[m][k]; t = P[m]['truth']
            p2 = np.maximum(p[:2048], p[2048:]); t2 = t[:2048] | t[2048:]
            au.append(roc_auc_score(t2, p2))
            tv.append(max(tani(p2 >= th, t2) for th in np.arange(0.05, 0.96, 0.05)))  # oracle threshold per molecule
        res[k] = dict(auc2048=round(float(np.mean(au)), 3), tani2048_oracle_thr=round(float(np.mean(tv)), 3))
    return res

if __name__ == '__main__':
    main()
