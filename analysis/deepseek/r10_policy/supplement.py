"""R10_POLICY sensitivities: (a) sanpier builder (weak-member bound), (b) depth-2000 outsider pool
(r8_full.pkl, shared queries, same builder lists from the 300-prefix fusion), (c) uniform 6-25 band."""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import measure_policy as M  # noqa: E402  (wraps stdout on import)

W = M.W


def e2e_from(evals, inpref):
    A = {pol: np.array(M.strata_rows(evals)[pol], float) for pol in M.POLICIES}

    def run(idx):
        out = {}
        ip = inpref[idx]
        for pol in M.POLICIES:
            a = A[pol][idx]
            if ip.any():
                resc_ip = a[ip, 3].mean()
                d_r1, d_25, d_625 = a[ip, 0].mean(), a[ip, 1].mean(), a[ip, 2].mean()
            else:
                resc_ip = d_r1 = d_25 = d_625 = 0.0
            out[pol] = dict(resc_ip=resc_ip, d_r1=d_r1, d_25=d_25, d_625=d_625,
                            e2e_board=M.MIX['r1'] * d_r1 + M.MIX['b25'] * d_25 + M.MIX['b625'] * d_625
                            + M.MIX['absent'] * M.Q_BOARD * resc_ip)
        return out
    return run(np.arange(len(evals)))


def show(tag, uni, evals, inpref):
    pt = e2e_from(evals, inpref)
    print(f'--- {tag} (n={len(uni)}, in-prefix {int(inpref.sum())})')
    for pol in M.POLICIES:
        p = pt[pol]
        print(f"  {pol:9s} resc|ip {p['resc_ip']:.4f} d25 {p['d_25']:+.5f} d625 {p['d_625']:+.5f} "
              f"e2e_board {p['e2e_board']:+.5f}")
    return pt


def main():
    tc = json.load(open(os.path.join(HERE, 'pool_tckeys.json')))
    out = {}

    # (a) sanpier builder
    uni = M.load_universe(tc)
    inpref = np.array([u['t'] is not None for u in uni])
    evals = [M.evaluate_query(u, builder='sanpier') for u in uni]
    out['sanpier_builder'] = show('sanpier builder (weak-member bound)', uni, evals, inpref)

    # (c) uniform 6-25 band (same evals as the primary fusion run)
    evals = [M.evaluate_query(u) for u in uni]
    pmf_real = dict(M.PMF625)
    M.PMF625.clear()
    M.PMF625.update({r: 1 / 20 for r in range(6, 26)})
    out['uniform_625'] = show('uniform 6-25 band', uni, evals, inpref)
    M.PMF625.clear()
    M.PMF625.update(pmf_real)

    # (b) depth-2000 outsider pool (r8_full), builder order from the 300-prefix fusion
    rows300 = {str(r['qk']): r for r in pd.read_pickle(os.path.join(W, 'r5_scores_300.pkl'))['rows']}
    rows2000 = pd.read_pickle(os.path.join(W, 'r8_full.pkl'))['rows']
    uni2, orders2 = [], []
    for r8 in rows2000:
        qk = str(r8['qk'])
        r3 = rows300.get(qk)
        if r3 is None or len(r3['keys']) < 26:
            continue
        keys8 = [str(k) for k in r8['keys']]
        keys3 = [str(k) for k in r3['keys']]
        pos8 = {k: i for i, k in enumerate(keys8)}
        # builder: blind fusion z over the 300-prefix only, mapped into the 2000 index space
        sb = (M.LAM[0] * M.dpz(np.array(r3['v10'], float)) + M.LAM[1] * M.dpz(np.array(r3['v9'], float))
              + M.LAM[2] * M.dpz(np.array(r3['cp'], float)) + M.LAM[3] * M.dpz(np.array(r3['v11'], float)))
        order3 = [keys3[i] for i in np.argsort(-sb, kind='stable')]
        u = dict(qk=qk, keys=keys8, tckeys=[tc[s] for s in r8['smiles']],
                 t=keys8.index(qk) if qk in keys8 else None,
                 v10=np.array(r8['cp'], float), v9=np.array(r8['cp'], float),   # unused (order override)
                 cp=np.array(r8['cp'], float), v11=np.array(r8['v11'], float),
                 san=np.array(r8['san'], float), half=M.md5_half(qk))
        uni2.append(u)
        orders2.append([pos8[k] for k in order3 if k in pos8])
    inpref2 = np.array([u['t'] is not None for u in uni2])
    evals2 = [M.evaluate_query(u, order=o) for u, o in zip(uni2, orders2)]
    out['depth2000'] = show('depth-2000 outsider pool (r8_full)', uni2, evals2, inpref2)

    json.dump(out, open(os.path.join(HERE, 'supplement.json'), 'w'), indent=1, default=float)
    print('wrote supplement.json')


if __name__ == '__main__':
    main()
