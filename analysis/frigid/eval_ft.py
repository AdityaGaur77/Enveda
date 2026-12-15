"""Fine-tuned MIST (kaggle/mist_ft output) on the same 60 clean hardbench molecules as fpcompare.py: Tanimoto / AUC
(threshold tuned on the same 148-150 TUNE molecules), then FRIGID top-1 conditioned on the thresholded fingerprint.
work/frigid/venv/Scripts/python.exe -I -X utf8 analysis/frigid/eval_ft.py --ckpt work/mist_ft/mist_ft_best.pt [--no-frigid]
  --ckpt base   = original mist_msg_aug.ckpt through the same featurizer (apples-to-apples baseline)
Out: work/frigid/eval_ft_<name>.json, work/frigid/gen_ft_<name>.jsonl (run_frigid format; evaluate.py can score it)."""
import argparse, json, os, random, sys, time
import numpy as np
import pandas as pd
import torch

ROOT = 'C:/Users/adity/Downloads/Enveda'
W = f'{ROOT}/work/frigid'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_frigid as R  # noqa: E402  (sets the FRIGID src path, safe loader, DLM sampler)
sys.path.insert(0, f'{ROOT}/analysis/mist_ft')
import feat as F  # noqa: E402  (the featurizer the fine-tune was trained with)
sys.path.insert(0, f'{ROOT}/analysis/extlib')
from keys import _key  # noqa: E402
from rdkit import Chem  # noqa: E402
from rdkit.Chem import rdFingerprintGenerator  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)


def tani(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def load(path):
    if path == 'base':
        return R.load_mist(f'{W}/dl/mist_msg_aug.ckpt')
    from mist.models.scaled import ScaledMIST
    ck = torch.load(path, map_location='cpu', weights_only=True)
    m = ScaledMIST(**ck['config']); m.load_state_dict(ck['state_dict'], strict=True)
    print('[ft] step', ck.get('step'), 'hours', ck.get('hours'), 'val', json.dumps(ck.get('val'))[:300], flush=True)
    return m.eval()


@torch.no_grad()
def predict(model, formula, specs, maxp):
    fs = [F.featurize(formula, s.adduct, s.mz, s.it, maxp=maxp) for s in specs]
    fs = [f for f in fs if f is not None]
    return model(F.collate(fs))[0].numpy().mean(0) if fs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True); ap.add_argument('--n-tune', type=int, default=150)
    ap.add_argument('--maxp', type=int, default=20); ap.add_argument('--no-frigid', action='store_true')
    ap.add_argument('--n-samples', type=int, default=64); ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--threads', type=int, default=16); ap.add_argument('--limit', type=int, default=0, help='FRIGID on the first N eval mols only')
    a = ap.parse_args()
    torch.set_num_threads(a.threads); random.seed(0); np.random.seed(0); torch.manual_seed(0)
    name = 'base' if a.ckpt == 'base' else os.path.splitext(os.path.basename(a.ckpt))[0]
    # same molecule selection as fpcompare.py
    A = pd.read_parquet(f'{W}/mols_all.parquet').drop_duplicates('mid')
    ev = [json.loads(l)['mid'] for l in open(f'{W}/gen_mist.jsonl', encoding='utf8')]
    ev = [m for m in ev if m.startswith('hb:')]
    H = A[(A.set == 'hb') & (A.heavy <= 40)]
    tune = H[~H.mid.isin(ev)].sample(n=a.n_tune, random_state=1).mid.tolist()
    S = pd.read_parquet(f'{ROOT}/work/hardbench/bench_hard_spectra.parquet')
    S = S[S.mid.isin(set(ev + tune)) & S.adduct.isin(set(F.ADDUCT))]
    excl = set(open(f'{ROOT}/work/mist_ft_ds/excluded_ik14.txt').read().split())
    Mi = A.set_index('mid')
    assert all(Mi.loc[m].ik14 in excl or Mi.loc[m].key in excl for m in ev + tune), 'eval molecule not in the fine-tune holdout'
    model = load(a.ckpt)
    P, T, part = {}, {}, {}
    for mid in ev + tune:
        g = S[S.mid == mid].head(8)
        p = predict(model, Mi.loc[mid].formula, list(g.itertuples()), a.maxp) if len(g) else None
        if p is None:
            continue
        P[mid] = p; T[mid] = GEN.GetFingerprintAsNumPy(Chem.MolFromSmiles(Mi.loc[mid].smiles)).astype(bool)
        part[mid] = 'eval' if mid in ev else 'tune'
    em = [m for m in P if part[m] == 'eval']; tm = [m for m in P if part[m] == 'tune']
    grid = np.round(np.arange(0.05, 0.96, 0.025), 3)
    thr = float(max(grid, key=lambda t: np.mean([tani(P[m] >= t, T[m]) for m in tm])))
    rep = dict(ckpt=a.ckpt, maxp=a.maxp, n_eval=len(em), n_tune=len(tm), threshold=thr,
               tanimoto_eval=round(float(np.mean([tani(P[m] >= thr, T[m]) for m in em])), 3),
               auc_eval=round(float(np.mean([roc_auc_score(T[m], P[m]) for m in em])), 3),
               ref_fpcompare_mist=dict(tanimoto_eval=0.465, auc_eval=0.917))
    print(json.dumps(rep), flush=True)
    if not a.no_frigid:
        out = f'{W}/gen_ft_{name}.jsonl'
        done = {json.loads(l)['mid']: json.loads(l) for l in open(out, encoding='utf8')} if os.path.exists(out) else {}
        dlm = R.load_dlm(f'{W}/dl/frigid_pretrained_checkpoints/DLM.ckpt'); sampler = R.make_sampler(dlm)
        plen_of = R.fit_length_model(dlm.tokenizer, set(A.ik14))
        with open(out, 'a', encoding='utf8') as fo:
            for mid in (em[:a.limit] if a.limit else em):
                if mid in done:
                    continue
                r = Mi.loc[mid]; t1 = time.time()
                fp_bin = (P[mid] >= thr).astype(np.float32)
                preds, gen, nvalid = R.generate(sampler, fp_bin, r.formula, plen_of(r.formula), a.n_samples, a.batch, 1.0, 10.0)
                rec = dict(mid=mid, set='hb', formula=r.formula, n_spec=0, fp_bits=int(fp_bin.sum()),
                           fp_vs_truth=tani(fp_bin > 0, T[mid]), gen=gen, valid=nvalid, sec=round(time.time() - t1, 1),
                           preds=preds[:50])
                fo.write(json.dumps(rec) + '\n'); fo.flush(); done[mid] = rec
                print(mid, 'fp~truth %.2f' % rec['fp_vs_truth'], rec['sec'], 's', flush=True)
        ranks = []
        for mid in [m for m in em if m in done]:
            keys = [_key(p[0]) for p in done[mid].get('preds', [])]
            ranks.append(keys.index(Mi.loc[mid].key) + 1 if Mi.loc[mid].key in keys else 99)
        ranks = np.array(ranks)
        rep['frigid'] = dict(n=len(ranks), top1=round(float((ranks == 1).mean()), 3), top10=round(float((ranks <= 10).mean()), 3),
                             ref_mist_top1=0.083, ref_oracle_top1=0.55)
    json.dump(rep, open(f'{W}/eval_ft_{name}.json', 'w'), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
