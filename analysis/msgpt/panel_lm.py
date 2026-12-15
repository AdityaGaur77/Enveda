"""MS-GPT step 2: the conditional molecule language model (ms_gpt_mlm.pt + NPLIB1 posterior-aligned LoRA adapter) as a
candidate scorer on the panel. Per molecule: NPLIB1 MIST posterior (mean over [M+H]+ spectra, as panel_mist.py) ->
density-calibrated query band (NPLIB1 thresholds 0.062-0.292, NQ queries) + formula vector; each candidate's SAFE
string is scored by its log-likelihood under every query; score = log-mean-exp over queries ('ll') and the same per
token ('llt'). Only panel molecules MIST never saw (not in NPLIB1 train). CPU.

work/fiora_venv/Scripts/python analysis/msgpt/panel_lm.py [--limit N] [--nq 5]
-> work/msgpt/panel_lm.json ({mid: {smiles: {ll, llt}}}) and metrics vs config R and R + MIST.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

os.environ.setdefault('HF_HUB_OFFLINE', '1'); os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
ROOT = r'C:/Users/adity/Downloads/Enveda'
A = f'{ROOT}/ext/msgpt/checkpoints'
OUT = f'{ROOT}/work/msgpt'
sys.path.insert(0, f'{ROOT}/analysis/msgpt')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--nq', type=int, default=5)
    a = ap.parse_args()
    import torch
    _tl = torch.load
    torch.load = lambda *x, **k: _tl(*x, **{**k, 'weights_only': True})     # never unpickle code from the share
    torch.set_num_threads(max(1, (os.cpu_count() or 8) - 2))
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    RDLogger.DisableLog('rdApp.*')
    import safe as sf
    from safe.tokenizer import SAFETokenizer
    from peft import PeftModel
    from ms_gpt.models.conditional_mlm import ConditionalMoleculeLanguageModel, normalize_mlm_checkpoint_state_dict
    from ms_gpt.data.mlm_pretraining_dataset import formula_str_to_vec
    from ms_gpt.data.posterior_queries import density_calibrated_query_band
    from ms_gpt.models.mist_nplib1_encoder import NPLIB1MISTEncoder
    import panel_mist as PM
    t0 = time.time()
    tk = SAFETokenizer.from_pretrained(f'{A}/safe_gpt_base').get_pretrained(); tk.add_tokens(['<', '>'])
    bos, eos = tk.bos_token_id, tk.eos_token_id
    model = ConditionalMoleculeLanguageModel(vocab_size=len(tk), d_model=768, n_layers=12, n_heads=12, fp_bits=4096,
                                             fp_encoder_layers=2, cross_attn_every_n=2, max_seq_len=256, dropout=0.0)
    model.load_state_dict(normalize_mlm_checkpoint_state_dict(torch.load(f'{A}/mlm/ms_gpt_mlm.pt', map_location='cpu')))
    model = PeftModel.from_pretrained(model, f'{A}/posterior_aligned_adapters/nplib1', is_trainable=False).merge_and_unload().eval()
    enc = NPLIB1MISTEncoder(checkpoint_path=f'{A}/mist/mist_nplib1.pt', device='cpu')
    print(f'models loaded {time.time()-t0:.0f}s', flush=True)
    panel = json.load(open(f'{ROOT}/work/glacier_ft_data2/panel_eval.json'))
    leak = set(json.load(open(f'{OUT}/panel_in_nplib1.json')))
    panel = [m for m in panel if m['mid'] not in leak]
    if a.limit:
        panel = panel[:a.limit]
    res = {}
    for k, m in enumerate(panel):
        items = []
        for sp in m['spectra']:
            if sp['adduct'] != '[M+H]+':
                continue
            pf = PM.annotate(sp['mz'], sp['it'], m['formula'], float(sp['prec']))
            if pf is not None:
                ce = sp.get('ce_ev') or []
                items.append((pf, float(sp['prec']), float(np.mean(ce)) if len(ce) else np.nan))
        if not items:
            continue
        pi = enc.predict_from_raw([x[0] for x in items], [x[1] for x in items], [m['formula']] * len(items),
                                  ['[M+H]+'] * len(items), [x[2] for x in items]).float().numpy().mean(0)
        Q = torch.tensor(density_calibrated_query_band(pi, a.nq, 0.062, 0.292), dtype=torch.float32)
        fv = torch.tensor(formula_str_to_vec(m['formula']), dtype=torch.float32)
        sc = {}
        with torch.no_grad():
            for c in m['cands']:
                try:
                    s = sf.encode(c['smiles'])
                except Exception:
                    s = None
                if not s:
                    continue
                ids = [bos] + tk.encode(s, add_special_tokens=False)[:254] + [eos]
                x = torch.tensor(ids, dtype=torch.long)[None].repeat(len(Q), 1)
                lg = model(input_ids=x, fingerprint=Q, formula_vec=fv[None].repeat(len(Q), 1)).logits
                lp = torch.log_softmax(lg[:, :-1].float(), -1).gather(-1, x[:, 1:, None])[..., 0].sum(1)   # (NQ,)
                ll = float(torch.logsumexp(lp, 0) - np.log(len(Q)))
                sc[c['smiles']] = dict(ll=ll, llt=ll / (len(ids) - 1))
        res[m['mid']] = sc
        if (k + 1) % 10 == 0:
            print(f'  {k+1}/{len(panel)} molecules {time.time()-t0:.0f}s', flush=True)
            json.dump(res, open(f'{OUT}/panel_lm.json', 'w'))
    json.dump(res, open(f'{OUT}/panel_lm.json', 'w'))

    gl = json.load(open(f'{ROOT}/work/fiora/panel_glacier.json'))
    mi = json.load(open(f'{OUT}/panel_mist.json'))
    rows = {}
    for m in panel:
        cs = m['cands']
        if len(cs) < 2 or m['mid'] not in res:
            continue
        ti = [i for i, c in enumerate(cs) if c['truth']][0]
        fp = np.array([c['fp'] for c in cs], float); sm = [c['smiles'] for c in cs]
        g = np.nanmean(np.vstack([[gl[t].get(m['mid'], {}).get(s, np.nan) for s in sm] for t in ('stock', 'ft2')]), 0)
        v = np.array([mi.get(m['mid'], {}).get(s, {}).get('cos', np.nan) for s in sm])
        if not np.isfinite(fp[ti]) or not np.isfinite(g[ti]):
            continue
        R = PM._z(fp) + 1.25 * PM._z(g)
        RM = R + 2.0 * PM._z(v)
        rows.setdefault('R', []).append(PM.rr_of(R, ti))
        rows.setdefault('R + 2 MIST', []).append(PM.rr_of(RM, ti))
        for kind in ('ll', 'llt'):
            u = np.array([res[m['mid']].get(s, {}).get(kind, np.nan) for s in sm])
            rows.setdefault(f'LM {kind} alone', []).append(PM.rr_of(np.where(np.isfinite(u), u, -1e9), ti))
            for mu in (0.5, 1.0, 2.0):
                rows.setdefault(f'R + 2 MIST + {mu} LM {kind}', []).append(PM.rr_of(RM + mu * PM._z(u), ti))
    for k, v in rows.items():
        print(f'{k:30s} | n {len(v)} | MRR {np.mean(v):.4f} | top1 {np.mean([x == 1 for x in v]):.3f}')


if __name__ == '__main__':
    main()
