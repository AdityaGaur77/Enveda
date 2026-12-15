"""REOPEN test: is the closure of the graft consensus rule justified by its one real LB run?

Inputs (read-only): the panel artefacts of analysis/graft/panel_test2.py -- 250 labelled timsTOF NP
molecules, every one removed from the measured parent library, products generated from the union of
measured + simulated parents (the deployed _GR_SIM config).  Rebuilds the DEPLOYED rule
(kaggle/p500/graft_cell.py: top product over parents 1-6 by (n_parents, p_modcos); rank 1 when
n_parents >= 4 and gscore >= 4) and measures it as a rank-1 takeover, then converts the panel
measurement into a public-LB expectation and a power statement for ONE run.

Also computed: the novelty ladder (parents with Tanimoto >= .85/.70/.55 to the truth removed) and
the exact audit facts of the scored run (graftun, 11-28: 0.509 vs base 0.509; commit-run audit
scored 204/400, top_gscore_ge4 15).

MRR accounting per fired molecule (truth moved by the rule):
  truth is the promoted product, was at rank r in 1..5  -> +(1 - 1/r) - (1/r ... ) net (1 - 1/r) -> 0.75 avg
  truth was absent from the list                        -> +1.0
  promoted product wrong, leader was the truth (p1)     -> -1.0
  promoted product wrong, leader also wrong             -> -1/r_old + 1/(r_old+1) ~ -0.10
"""
import json
import numpy as np
import pandas as pd

W = 'work/graft'
VAR = ['exact5', 'prec5', 'prec10', 'nov85', 'nov70', 'nov55']
N_MOL = 250
P1 = 0.51           # a511-nist rank-1 share: 0.511 total - 0.038 ranks 2-25 ~ 0.47; probes 0.44..0.53
M_HID = 400         # scored test rows
M_PUB = 125         # public split of the scored rows
RNG = np.random.default_rng(0)


def top_per_mol(df, kmax=6):
    return df[df.prank <= kmax].sort_values(['mid', 'n_parents', 'p_modcos'],
                                            ascending=[True, False, False]).groupby('mid').head(1).set_index('mid')


def surface(g):
    rows = []
    for npar in (2, 3, 4, 5, 6):
        for gs in (0.0, 3.0, 4.0, 5.0):
            f = (g.n_parents >= npar) & (g.gscore >= gs)
            nf = int(f.sum()); r = int((f & g.is_truth).sum())
            rows.append(dict(npar=npar, gs=gs, fired=nf, fire_rate=round(nf / len(g), 4), right=r,
                             wrong=int(nf - r), precision=round(r / nf, 3) if nf else None))
    return pd.DataFrame(rows)


def per_fire_gain(q, p1, gain_hit=0.75, loss_leader=1.0, loss_other=0.10):
    return q * gain_hit - (1 - q) * (p1 * loss_leader + (1 - p1) * loss_other)


def sim_public(m_fires, q, p1, nrep=20000):
    """distribution of the public (125-of-400) delta for m fires on the 400 rows."""
    out = np.empty(nrep)
    p = m_fires / M_HID
    for i in range(nrep):
        k = RNG.binomial(M_PUB, p)                 # fires landing in the public split
        ok = RNG.random(k) < q
        out[i] = (np.where(ok, 0.75, -(p1 * 1.0 + (1 - p1) * 0.10))).sum() / M_PUB
    return out


def main():
    out = dict(panel={}, surface={}, deploy={}, novelty={}, power={}, visible_audit={})
    print('== fire rate / precision surface (exact mass, union parents, 5 ppm)')
    g0 = top_per_mol(pd.read_parquet(f'{W}/panel2_products_exact5.parquet'))
    s = surface(g0)
    print(s.to_string(index=False))
    out['surface']['exact5'] = s.to_dict('records')

    print('\n== deployed gate n_parents>=4 & gscore>=4 : novelty ladder')
    dep = {}
    for v in VAR:
        g = top_per_mol(pd.read_parquet(f'{W}/panel2_products_{v}.parquet'))
        f = (g.n_parents >= 4) & (g.gscore >= 4)
        nf = int(f.sum()); r = int((f & g.is_truth).sum()); q = r / nf if nf else float('nan')
        d = (nf / len(g)) * per_fire_gain(q, P1)
        dep[v] = dict(molecules=len(g), fired=nf, fire_rate=round(nf / len(g), 4), right=r,
                      precision=round(q, 3), d_mrr_per_400=round(d, 4),
                      gain_if_correct=round((nf / len(g)) * q * 0.75, 4),
                      loss_from_breaks=round((nf / len(g)) * (1 - q) * (P1 + (1 - P1) * 0.1), 4))
        print(f'  {v:7s} fires {nf:3d}/{len(g)} ({nf/len(g):.3f})  right {r:3d}  precision {q:.3f}'
              f'  -> dMRR per 400 {d:+.4f}   (gain {dep[v]["gain_if_correct"]:+.3f} / break cost {dep[v]["loss_from_breaks"]:+.3f})')
    out['deploy'] = dep

    # joint gate structure: of the gscore>=4 fires, how many also clear n_parents>=4
    f_gs = (g0.gscore >= 4)
    share_n4 = float(((g0.n_parents >= 4) & f_gs).sum() / f_gs.sum())
    out['visible_audit']['panel_share_of_gs4_that_clear_n4'] = round(share_n4, 3)
    print(f'\n  share of gscore>=4 fires that also clear n_parents>=4 (panel): {share_n4:.3f}')

    print('\n== the scored run (graftun 59028104, base vt509-nist 0.509 -> 0.509)')
    # commit-run audit on the visible 400: scored 204, top_gscore_ge4 15 (HANDOFF 11-28 01:20)
    vis = dict(scored=204, gs4=15, mols=400)
    for label, m in (('gs4 only (n>=1)', vis['gs4']), ('~n>=4 share', round(vis['gs4'] * share_n4))):
        for q in (dep['exact5']['precision'], dep['nov70']['precision'], 0.5, 0.39):
            d = m / M_HID * per_fire_gain(q, P1)
            sd = sim_public(m, q, P1).std()
            p_tie = float((sim_public(m, q, P1) <= 0.004).mean())
            print(f'  m={m:2d} ({label:14s}) q={q:.2f}: E[dPublic]={d:+.4f}  SD(subsample)={sd:.4f}'
                  f'  P(observed <= 0.004)={p_tie:.2f}')
            out['visible_audit'].setdefault(label, {}).setdefault(f'q{q:.2f}',
                                                                  dict(m=m, d=round(d, 4), sd=round(sd, 4), p_tie=p_tie))
    out['visible_audit']['run'] = dict(base='vt509-nist 0.509', result=0.509, delta=0.0, runs=1,
                                       scored=204, gs4=15, rank1_promotions_audited=None)

    print('\n== break-even and what +0.015 needs')
    for gh in (0.75,):
        be = P1 * 1.0 / (gh + P1 * 1.0 + (1 - P1) * 0.1)
        print(f'  break-even precision at gain {gh}: {be:.3f}')
        for q in (dep['exact5']['precision'], dep['nov70']['precision']):
            m_need = 0.015 * M_PUB / per_fire_gain(q, P1)
            print(f'  at q={q:.2f}: +0.015 public needs {m_need:.1f} fires in the public split '
                  f'= {m_need * M_HID / M_PUB:.0f} of 400 ({m_need * M_HID / M_PUB / M_HID:.2%})')
            out['power'][f'q{q:.2f}'] = dict(breakeven=round(be, 3), fires_pub=round(m_need, 1),
                                            fires_400=round(m_need * M_HID / M_PUB, 1))
    # SD of the public delta by fire count at the panel precision
    print('\n== power: SD of the public delta vs number of fires (q = panel precision)')
    for m in (5, 10, 15, 20, 40):
        d = sim_public(m, dep['exact5']['precision'], P1)
        print(f'  m={m:2d}: E={d.mean():+.4f}  SD={d.std():.4f}  P(>=0.008)={float((d >= 0.008).mean()):.2f}'
              f'  P(<=0.004)={float((d <= 0.004).mean()):.2f}')
        out['power'][f'm{m}'] = dict(mean=round(float(d.mean()), 4), sd=round(float(d.std()), 4),
                                     p_ge_008=float((d >= 0.008).mean()), p_le_004=float((d <= 0.004).mean()))
    json.dump(out, open('analysis/deepseek/graft_reopen.json', 'w'), indent=1)
    print('\nwrote analysis/deepseek/graft_reopen.json')


if __name__ == '__main__':
    main()
