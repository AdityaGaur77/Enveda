"""Score a r1bench bench with SpecBridge (DreaMS -> ChemBERTa space, cosine), CPU.

work/fiora_venv/Scripts/python.exe -I analysis/specbridge/score_specbridge.py \
    --ckpt work/specbridge/dl/zen/SpecBridge_MSGYM_checkpoint.pt --chemberta work/specbridge/dl/chemberta \
    --bench work/r1bench/bench_npc.json --name specbridge_msgym --smiles kekule|aromatic|both [--max-peaks 128]
 -> work/r1bench/scores_neural_<name>_npc.json  {mid: {cand key: [cos, cos, cos]}}  (judge.py --nn <name> reads [2])
    + work/specbridge/<name>_npc_meta.json (timings, checkpoint info)
Checkpoint read with torch.load(weights_only=True) only (fails closed if it needs pickle).
The DreaMS weights (last 2 layers fine-tuned) are inside the adapter checkpoint; ssl_model.ckpt is NOT loaded (it needs
full pickle: msml.* classes).
"""
import argparse
import importlib.util
import json
import os
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def _mod():
    sp = importlib.util.spec_from_file_location('sb_model', os.path.join(HERE, 'sb_model.py'))
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    return m


def load_sd(path):
    # weights_only=True; only extra allow-listed global is torch's own UninitializedParameter (found by a static
    # pickletools scan: OrderedDict, FloatStorage, _rebuild_tensor_v2, UninitializedParameter)
    from torch.nn.parameter import UninitializedParameter
    with torch.serialization.safe_globals([UninitializedParameter]):
        obj = torch.load(path, map_location='cpu', weights_only=True)
    if isinstance(obj, dict) and 'model' in obj and isinstance(obj['model'], dict):
        return obj['model'], {k: (v if isinstance(v, (int, float, str, bool)) else type(v).__name__) for k, v in obj.items() if k != 'model'}
    return obj, {}


def peaks_of(s, cap):
    mz, it = np.asarray(s['mz'], np.float32), np.asarray(s['it'], np.float32)
    k = (mz > 0) & (it > 0)
    mz, it = mz[k], it[k]
    if len(mz) == 0:
        return None
    if cap and len(mz) > cap:
        sel = np.sort(np.argsort(it)[-cap:]); mz, it = mz[sel], it[sel]
    o = np.argsort(mz)
    return np.stack([mz[o], it[o] / it.max()], 1)


def canon(smi, kek):
    from rdkit import Chem
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    if kek:
        Chem.Kekulize(m, clearAromaticFlags=True)
        return Chem.MolToSmiles(m, kekuleSmiles=True)
    return Chem.MolToSmiles(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--chemberta', required=True)
    ap.add_argument('--bench', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--smiles', default='aromatic', choices=['aromatic', 'kekule', 'both'])
    ap.add_argument('--max-peaks', type=int, default=128)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--threads', type=int, default=12)
    a = ap.parse_args()
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(a.threads)
    M = _mod()
    t0 = time.time()
    sd, extra = load_sd(a.ckpt)
    print('ckpt keys', len(sd), 'extra', extra, flush=True)
    net = M.SpecBridge(sd).eval()
    cb = M.ChemBERTa(a.chemberta, sd)
    print('model', net.info, 'chemberta in ckpt max|diff|', getattr(cb, 'ckpt_diff', None), f'{time.time() - t0:.0f}s', flush=True)
    del sd
    bench = json.load(open(a.bench))
    if a.limit:
        bench = bench[:a.limit]
    styles = ['aromatic', 'kekule'] if a.smiles == 'both' else [a.smiles]
    # candidates
    t1 = time.time()
    uniq = sorted({c['smiles'] for m in bench for c in m['cands']})
    emb = {}
    for st in styles:
        cs = {s: canon(s, st == 'kekule') for s in uniq}
        ok = [s for s in uniq if cs[s]]
        E = cb.embed([cs[s] for s in ok])
        emb[st] = {s: E[i] for i, s in enumerate(ok)}
    t_mol = time.time() - t1
    print('candidates', len(uniq), f'embedded in {t_mol:.0f}s', flush=True)
    # spectra
    t2 = time.time()
    out = {st: {} for st in styles}
    nspec, fail = 0, 0
    for i, m in enumerate(bench):
        Q = []
        for s in m['spectra']:
            p = peaks_of(s, a.max_peaks)
            if p is not None and len(p) >= 1:
                Q.append(net.query(torch.from_numpy(p).unsqueeze(0))[0])   # one spectrum per pass: no padding effects
        nspec += len(Q)
        if not Q:
            fail += 1
            continue
        Q = torch.stack(Q)
        for st in styles:
            cs = [c for c in m['cands'] if c['smiles'] in emb[st]]
            if len(cs) < 2:
                continue
            C = torch.stack([emb[st][c['smiles']] for c in cs])
            sim = (Q @ C.T).mean(0).numpy()
            out[st][m['mid']] = {c['key']: [float(v)] * 3 for c, v in zip(cs, sim)}
        if (i + 1) % 100 == 0:
            print(i + 1, '/', len(bench), f'{time.time() - t2:.0f}s', flush=True)
    t_spec = time.time() - t2
    tag = os.path.splitext(os.path.basename(a.bench))[0].replace('bench', '')
    for st in styles:
        nm = a.name + ('' if len(styles) == 1 else f'_{st}')
        json.dump(out[st], open(f'{ROOT}/work/r1bench/scores_neural_{nm}{tag}.json', 'w'))
    meta = dict(ckpt=a.ckpt, info=net.info, extra=extra, n_mol=len(bench), n_cand=len(uniq), n_spec=nspec, fail=fail,
                sec_cand_embed=t_mol, sec_spectra=t_spec, max_peaks=a.max_peaks, styles=styles,
                chemberta_ckpt_diff=getattr(cb, 'ckpt_diff', None), threads=a.threads)
    os.makedirs(f'{ROOT}/work/specbridge', exist_ok=True)
    json.dump(meta, open(f'{ROOT}/work/specbridge/{a.name}{tag}_meta.json', 'w'), indent=1)
    print(meta, flush=True)


if __name__ == '__main__':
    main()
