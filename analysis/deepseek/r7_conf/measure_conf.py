"""R7_CONF stage 1: leader-confidence vs margin ordering of the p531s arm-a swap cap.

Question (TASK_R7_CONF): should the cap-15 fire list be ordered by LOWEST leader softmax confidence
(p531cf) instead of the shipped largest-agreed-margin? Plus entropy of the fused softmax, and cap 30.

Protocol (frozen before any R7 number was read; reuses R5_SWAPBENCH caches verbatim):
- Population = R5 bench_npc fire set: eligible mols, has_gl==False (bench proxy for ICE-blind arm a),
  lib_max < 0.825 (deployed guard), >=1 4/4-agreed challenger (n_agree==4, same formula, different
  metric key, all 4 raws > leader). Per-mol pick = max margin44, tie-break -fused, then rank
  (= fires_from_pairs / deployed cell semantics). The cap orderings only choose WHICH mols fire.
- conf = softmax over the top-25 of fused z with blind lams LAMS_A=(.48,.22,.16,.14) (V10,V9,CP,V11),
  fused z missing -> 0.0, z = c2_z (ddof-0 over finite, <2 finite -> NaN)  [p531cf cell 41 code].
  entropy = -sum p ln p (nats) over the same softmax.
- Arms: cap {15, 30} x ordering {margin: (-margin,-fused,mid) shipped; conf: (conf asc,-margin,mid)
  = p531cf; entropy: (-H,-margin,mid)}.
- dRR per pick: chal truth -> 1-1/rank (W); leader truth -> -0.5 (L); else 0. dMRR denominator 1016.
- md5 halves; paired molecule-level bootstrap 95% CI on test dMRR (10k, rng(0)); paired dCI for
  conf-vs-margin and entropy-vs-margin (same resample).
- Jitter control: 120 draws, 2%-of-list-sd gaussian jitter on the 4 neural raw matrices, whole arm
  re-run per draw (4/4 gate, pick, conf/entropy, orderings, caps), fit-selected within the 6-arm
  family, reported as jitter median + p90 of test dMRR; every arm must beat it.
- Deciles: over the 45 fire mols, qcut-10 by conf (asc) and by pick margin (desc): n, W, L,
  P(chal=truth), net W-L, sum dRR; Spearman rho (conf vs dRR, margin vs dRR).
Outputs: analysis/deepseek/r7_conf/arms_r7.json, deciles_conf.csv, deciles_margin.csv, jitter_r7.json
"""
import hashlib
import io
import json
import math
import os
import sys

import numpy as np
import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
HERE = os.path.dirname(os.path.abspath(__file__))
R5 = os.path.abspath(os.path.join(HERE, '..', 'r5bench'))
N_BENCH = 1016
GUARD = 0.825
LAMS_A = (0.48, 0.22, 0.16, 0.14)          # V10, V9, CP, V11 (blind) — same grid as shipped/p531cf
ARMS = [(o, c) for c in (15, 30) for o in ('margin', 'conf', 'entropy')]
ARM_NAME = {('margin', 15): 'margin15_shipped', ('conf', 15): 'conf15_p531cf', ('entropy', 15): 'entropy15',
            ('margin', 30): 'margin30', ('conf', 30): 'conf30', ('entropy', 30): 'entropy30'}
N_DRAWS = 120


def c2_z(a):
    """swap-cell _c2_z over the list: ddof-0 on finite; <2 finite -> all NaN; sd<1e-9 -> 0/NaN."""
    fin = np.isfinite(a)
    if fin.sum() < 2:
        return np.full(len(a), np.nan)
    sd = float(np.std(a[fin]))
    if sd < 1e-9:
        return np.where(fin, 0.0, np.nan)
    mu = float(np.mean(a[fin]))
    return np.where(fin, (a - mu) / sd, np.nan)


def conf_entropy(raws, n):
    """p531cf cell-41 conf/entropy for the leader (index 0): fused z (LAMS_A, missing->0) softmax over n members."""
    fz = np.zeros(n)
    for lam, row in zip(LAMS_A, raws):
        z = c2_z(row)
        fz += lam * np.where(np.isfinite(z), z, 0.0)
    m = fz.max()
    e = np.exp(fz - m)
    p = e / e.sum()
    conf = float(p[0])
    ent = float(-(p * np.log(np.clip(p, 1e-300, None))).sum())
    return conf, ent


def md5_half(mid):
    return 'fit' if int(hashlib.md5(str(mid).encode()).hexdigest(), 16) % 2 == 0 else 'test'


def load_universe():
    """Per fire mol: top25, raw matrix (4 x n, NaN-ok), pick (smiles, margin, fused, rank), dRR, half."""
    mols = pd.read_parquet(os.path.join(R5, 'mols_npc.parquet'))
    pairs = pd.read_parquet(os.path.join(R5, 'pairs_npc.parquet'))
    e = mols[mols.eligible == True]  # noqa: E712
    blind = e[e['has_gl'] == False]  # noqa: E712
    blindg = blind[blind['lib_max'] < GUARD]
    fire_mids = sorted(set(pairs[(pairs.n_agree == 4) & pairs.mid.isin(set(blindg.mid))].mid))
    pall = pairs[pairs.mid.isin(set(fire_mids))]
    chals = {mid: {str(x.smiles): int(x.rank) for x in g.itertuples(index=False)} for mid, g in pall.groupby('mid')}
    p4 = pairs[(pairs.n_agree == 4) & pairs.mid.isin(set(fire_mids))].copy()
    p4 = p4.sort_values(['mid', 'margin44', 'fused', 'rank'], ascending=[True, False, False, True])
    pick = p4.groupby('mid', as_index=False).first().set_index('mid')

    def drr_of(r):
        if r.chal_is_truth:
            return 1.0 - 1.0 / r['rank'], 'W'
        if r.leader_is_truth:
            return -0.5, 'L'
        return 0.0, 'N'

    uni = {}
    for r in blindg.itertuples(index=False):
        if r.mid not in fire_mids:
            continue
        smis = json.loads(r.top25)
        raws = np.array([[x if (x is not None and math.isfinite(x)) else np.nan
                          for x in row] for row in json.loads(r.raws4)], dtype=np.float64)
        p = pick.loc[r.mid]
        drr, out = drr_of(p)
        # truth flags for every 4/4 challenger (jitter may change the pick) + leader truth
        chal_truth = {x.smiles: int(x.rank) for x in p4[p4.mid == r.mid].itertuples(index=False) if x.chal_is_truth}
        lead_truth = bool(r.leader_truth)
        uni[r.mid] = dict(smis=smis, raws=raws, n=len(smis), pick=p.smiles, pick_margin=float(p.margin44),
                          pick_fused=float(p['fused']), pick_rank=int(p['rank']), drr=drr, out=out,
                          half=md5_half(r.mid), lib=float(r.lib_max), leader_truth=lead_truth,
                          chal_truth=chal_truth, chals=chals[r.mid])
    # sanity: recomputed margins must equal the R5-cached ones
    for mid, u in uni.items():
        raws, smis = u['raws'], u['smis']
        rl = raws[:, 0]
        Z = [c2_z(raws[si]) for si in range(4)]
        zl = [Z[si][0] for si in range(4)]
        cands = {}
        for s, rk in u['chals'].items():
            i = rk - 1
            rc = raws[:, i]
            if not np.all(np.isfinite(rc)) or not np.all(rc > rl):
                continue
            dz = [Z[si][i] - zl[si] for si in range(4)]
            if not all(math.isfinite(v) for v in dz):
                continue
            cands[smis[i]] = (min(dz), sum(l * (d if math.isfinite(d) else 0.0) for l, d in zip(LAMS_A, dz)), i + 1)
        b = min(cands.items(), key=lambda kv: (-kv[1][0], -kv[1][1], kv[1][2]))
        assert b[0] == u['pick'] and abs(b[1][0] - u['pick_margin']) < 1e-9, (mid, b, u['pick'])
    return uni


def arm_universe(uni):
    """conf/entropy per mol + outcome maps; re-usable for jittered universes."""
    out = {}
    for mid, u in uni.items():
        conf, ent = conf_entropy(u['raws'], u['n'])
        out[mid] = dict(conf=conf, ent=ent, drr=u['drr'], margin=u['pick_margin'], fused=u['pick_fused'], half=u['half'])
    return out


def run_arms(A, cap=None):
    """A = arm_universe; returns {(ordering, cap): {mid: drr}} for the requested caps (default all)."""
    caps = (15, 30) if cap is None else (cap,)
    res = {}
    mids = sorted(m for m in A if A[m].get('fired', True))
    for c in caps:
        order = {'margin': sorted(mids, key=lambda m: (-A[m]['margin'], -A[m]['fused'], m)),
                 'conf': sorted(mids, key=lambda m: (A[m]['conf'], -A[m]['margin'], m)),
                 'entropy': sorted(mids, key=lambda m: (-A[m]['ent'], -A[m]['margin'], m))}
        for o, om in order.items():
            res[(o, c)] = {m: A[m]['drr'] for m in om[:c]}
    return res


def evaluate(fires, A, half=None):
    tot = w = l = nf = 0
    for mid, drr in fires.items():
        if half is not None and A[mid]['half'] != half:
            continue
        nf += 1
        tot += drr
        w += (drr > 0)
        l += (drr < 0)
    return dict(dMRR=tot / N_BENCH, fires=nf, W=w, L=l)


def boot_ci(fires, A, half='test', iters=10000, rng=None):
    mids = sorted(m for m in fires if A[m]['half'] == half)
    all_test = sorted(m for m in A if A[m]['half'] == half)
    vals = np.array([fires.get(m, 0.0) for m in all_test])
    n = len(all_test)
    idx = rng.integers(0, n, size=(iters, n))
    stats = vals[idx].sum(axis=1) / N_BENCH
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def jitter_universe(uni, rng):
    """Rebuild pick/margins/conf/entropy from 2%-sd jittered neural raws (jitter_pairs semantics)."""
    A = {}
    for mid, u in uni.items():
        raws = u['raws'].copy()
        for si in range(4):
            fin = np.isfinite(raws[si])
            sd = float(np.std(raws[si][fin])) if fin.sum() >= 2 else 0.0
            if sd > 0:
                raws[si, fin] += 0.02 * sd * rng.standard_normal(int(fin.sum()))
        rl = raws[:, 0]
        Z = [c2_z(raws[si]) for si in range(4)]
        zl = [Z[si][0] for si in range(4)]
        best = None
        for s, rk in u['chals'].items():
            i = rk - 1
            rc = raws[:, i]
            if not np.all(np.isfinite(rc)) or not np.all(rc > rl):
                continue
            dz = [Z[si][i] - zl[si] for si in range(4)]
            if not all(math.isfinite(v) for v in dz):
                continue
            key = (-min(dz), -sum(l * (d if math.isfinite(d) else 0.0) for l, d in zip(LAMS_A, dz)), rk)
            if best is None or key < best[0]:
                best = (key, s, rk)
        conf, ent = conf_entropy(raws, u['n'])
        if best is None:                     # jitter killed the fire: mol drops out of every arm this draw
            A[mid] = dict(conf=np.inf, ent=-np.inf, drr=0.0, margin=-np.inf, fused=0.0, half=u['half'], fired=False)
        else:
            _, psmi, prank = best
            if u['leader_truth']:
                drr = -0.5
            elif psmi in u['chal_truth']:
                drr = 1.0 - 1.0 / u['chal_truth'][psmi]
            else:
                drr = 0.0
            A[mid] = dict(conf=conf, ent=ent, drr=drr, margin=best[0][0] * -1, fused=-best[0][1],
                          half=u['half'], fired=True, pick=psmi)
    return A


def main():
    uni = load_universe()
    print(f'fire mols: {len(uni)}  halves: fit {sum(1 for u in uni.values() if u["half"] == "fit")} '
          f'test {sum(1 for u in uni.values() if u["half"] == "test")}')
    print(f'picks: W {sum(1 for u in uni.values() if u["out"] == "W")}  L {sum(1 for u in uni.values() if u["out"] == "L")}')
    A = arm_universe(uni)
    rng = np.random.default_rng(0)
    real = {}
    for key in ARMS:
        fires = run_arms(A, cap=key[1])[key]
        e_all, e_fit, e_test = evaluate(fires, A), evaluate(fires, A, 'fit'), evaluate(fires, A, 'test')
        ci = boot_ci(fires, A, rng=np.random.default_rng(0))
        real[key] = dict(cfg=key, all=e_all, fit=e_fit, test=e_test, ci=ci)
    # paired deltas on the test half (same resample for both arms)
    all_test = sorted(m for m in A if A[m]['half'] == 'test')

    def vec(fires):
        return np.array([fires.get(m, 0.0) for m in all_test])

    def dci(fa, fb, iters=10000, seed=0):
        d = vec(fa) - vec(fb)
        r = np.random.default_rng(seed)
        idx = r.integers(0, len(d), size=(iters, len(d)))
        stats = d[idx].sum(axis=1) / N_BENCH
        return float(np.mean(d) / N_BENCH), float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))

    F = {k: run_arms(A, cap=k[1])[k] for k in ARMS}
    deltas = {}
    for a, b in [(('conf', 15), ('margin', 15)), (('entropy', 15), ('margin', 15)),
                 (('conf', 30), ('margin', 30)), (('entropy', 30), ('margin', 30)),
                 (('margin', 30), ('margin', 15))]:
        m, lo, hi = dci(F[a], F[b])
        deltas[f'{ARM_NAME[a]}-{ARM_NAME[b]}'] = dict(dMRR=m, ci=[lo, hi])
    # cap overlap between orderings (board-visible fires)
    ov = {f'{ARM_NAME[a]}~{ARM_NAME[b]}': len(set(F[a]) & set(F[b]))
          for a, b in [(('conf', 15), ('margin', 15)), (('entropy', 15), ('margin', 15)),
                       (('conf', 30), ('margin', 30))]}
    # deciles
    rows = []
    for mid, a in A.items():
        rows.append(dict(mid=mid, conf=a['conf'], ent=a['ent'], margin=a['margin'], drr=a['drr'],
                         half=a['half'], out=uni[mid]['out']))
    D = pd.DataFrame(rows).sort_values('conf').reset_index(drop=True)
    D['conf_dec'] = pd.qcut(D.conf.rank(method='first'), 10, labels=range(1, 11))
    D['margin_dec'] = pd.qcut(D.margin.rank(method='first', ascending=False), 10, labels=range(1, 11))
    dec_conf = D.groupby('conf_dec', observed=True).apply(
        lambda g: pd.Series(dict(n=len(g), W=int((g.out == 'W').sum()), L=int((g.out == 'L').sum()),
                                 p_chal_truth=round(float((g.out == 'W').mean()), 3),
                                 net=int((g.out == 'W').sum() - (g.out == 'L').sum()),
                                 sum_dRR=round(float(g.drr.sum()), 4), mean_conf=round(float(g.conf.mean()), 4),
                                 mean_margin=round(float(g.margin.mean()), 4))), include_groups=False)
    dec_marg = D.groupby('margin_dec', observed=True).apply(
        lambda g: pd.Series(dict(n=len(g), W=int((g.out == 'W').sum()), L=int((g.out == 'L').sum()),
                                 p_chal_truth=round(float((g.out == 'W').mean()), 3),
                                 net=int((g.out == 'W').sum() - (g.out == 'L').sum()),
                                 sum_dRR=round(float(g.drr.sum()), 4), mean_conf=round(float(g.conf.mean()), 4),
                                 mean_margin=round(float(g.margin.mean()), 4))), include_groups=False)
    rho_conf = float(D[['conf', 'drr']].corr(method='spearman').iloc[0, 1])
    rho_ent = float(D[['ent', 'drr']].corr(method='spearman').iloc[0, 1])
    rho_marg = float(D[['margin', 'drr']].corr(method='spearman').iloc[0, 1])
    rho_cm = float(D[['conf', 'margin']].corr(method='spearman').iloc[0, 1])
    # jitter control: 120 draws, whole 6-arm grid per draw, fit-selected
    jit, wins = [], {ARM_NAME[k]: 0 for k in ARMS}
    jr = np.random.default_rng(7)
    for d in range(N_DRAWS):
        Aj = jitter_universe(uni, jr)
        Fj = run_arms(Aj)
        best = None
        for k in ARMS:
            efit = evaluate(Fj[k], Aj, 'fit')
            if best is None or efit['dMRR'] > best[0]:
                best = (efit['dMRR'], k)
        et = evaluate(Fj[best[1]], Aj, 'test')
        wins[ARM_NAME[best[1]]] += 1
        jit.append(dict(fit=best[0], test=et['dMRR'], fires=et['fires'], W=et['W'], L=et['L']))
        if (d + 1) % 30 == 0:
            print(f'jitter {d + 1}/{N_DRAWS}', flush=True)
    jtest = np.array([x['test'] for x in jit])
    jmed, jp90 = float(np.median(jtest)), float(np.percentile(jtest, 90))

    rows = []
    for key in ARMS:
        r = real[key]
        rows.append(dict(arm=ARM_NAME[key], fires=r['all']['fires'], W=r['all']['W'], L=r['all']['L'],
                         p_chal_truth=round(r['all']['W'] / r['all']['fires'], 3),
                         precision=round(r['all']['W'] / (r['all']['W'] + r['all']['L']), 3) if (r['all']['W'] + r['all']['L']) else float('nan'),
                         all_dMRR=round(r['all']['dMRR'], 5), fit_dMRR=round(r['fit']['dMRR'], 5),
                         test_dMRR=round(r['test']['dMRR'], 5),
                         test_CI=f"[{r['ci'][0]:+.5f},{r['ci'][1]:+.5f}]",
                         test_WL=f"{r['test']['W']}/{r['test']['L']}",
                         jit_test_med=round(jmed, 5), jit_test_p90=round(jp90, 5),
                         beats_jit_p90=bool(r['test']['dMRR'] > jp90), beats_jit_med=bool(r['test']['dMRR'] > jmed)))
    T = pd.DataFrame(rows)
    pd.set_option('display.width', 250)
    print(T.to_string(index=False))
    print('\npaired test-half deltas:'); [print(' ', k, f"{v['dMRR']:+.5f} [{v['ci'][0]:+.5f},{v['ci'][1]:+.5f}]") for k, v in deltas.items()]
    print('\ncap overlap:', ov)
    print(f'\nSpearman vs dRR: conf {rho_conf:+.3f}  entropy {rho_ent:+.3f}  margin {rho_marg:+.3f}  (conf~margin {rho_cm:+.3f})')
    print('\ndeciles by leader confidence (1 = least confident):'); print(dec_conf.to_string())
    print('\ndeciles by pick margin (1 = largest margin):'); print(dec_marg.to_string())
    print(f'\njitter (fit-selected, 120 draws): test median {jmed:+.5f} p90 {jp90:+.5f} | arm fit-wins {wins}')
    json.dump(dict(arms={f'{k[0]}|{k[1]}': real[k] for k in real}, deltas=deltas, overlap=ov,
                   rho=dict(conf=rho_conf, entropy=rho_ent, margin=rho_marg, conf_margin=rho_cm),
                   jitter=dict(n=N_DRAWS, test_med=jmed, test_p90=jp90, wins=wins, draws=jit)),
              open(os.path.join(HERE, 'arms_r7.json'), 'w'), indent=1, default=float)
    dec_conf.to_csv(os.path.join(HERE, 'deciles_conf.csv'))
    dec_marg.to_csv(os.path.join(HERE, 'deciles_margin.csv'))
    D.to_csv(os.path.join(HERE, 'fire_mols.csv'), index=False)
    print('\nwrote arms_r7.json, deciles_conf.csv, deciles_margin.csv, fire_mols.csv')


if __name__ == '__main__':
    main()
