"""R10_POLICY — end-to-end policy test of the p531dp deep outsider insertion on proxy lists.

Protocol (frozen before any R10 dMRR was computed; reuses R5/R8 caches, no new scoring):

Universe: work/r5_scores_300.pkl rows (150 leak-clean GNPS/MassBank queries, depth-300 scored
same-formula pool prefix, V10/V9/CP/V11/san all finite) with prefix >= 26 (25-list + >=1 outsider)
-> 125 queries. Truth = the qk row (measured: the tc-key of the pool row equals the tc-key of the
query truth smiles; exactly 1 tc-sibling per pool; no raw->tc merges). md5(qk) halves.
38/125 queries have the truth in the scored prefix ("in-prefix") — only those can measure the
present strata (the truth needs CP/V11 scores to be a scored list member); all 125 measure the
absent stratum (rescue possible only for in-prefix: the reach is carried explicitly).

Proxy list (the "real-looking" pipeline list): e160 blind fusion over the scored prefix,
s_b = .48 z(v10) + .22 z(v9) + .16 z(cp) + .14 z(v11) (z = deep-cell _dp_z: ddof-0 over finite,
unscored -> 0). Sensitivity: sanpier builder.

Configurations per query (member SET fixed, only order/truth membership change):
  present (in-prefix only): list = [truth] + builder top-24 of the rest; truth at parametric rank r
  absent:  list = builder top-25 excluding the truth ("the pipeline missed it")

Deep stage = exact replication of kaggle deep_cell.py (_dp_job/_dp_decide):
  outsiders = scored prefix minus list members (tc-key); CP-top-100 of outsiders (DP_DEPTH=100,
  NaN -> -inf, stable ties); z-set = list + those 100; s = dpz(cp) + dpz(v11) over the z-set;
  accept outsiders by descending s, skipping tc-keys already in the list; slots policies insert at
  their slots sequentially, truncate to 25; beat-all gate: bar = max s over list ranks 2-25, accept
  only s > bar; KEEP1: ranks 2-25 = top-24 by s among (members 2-25 u CP-top-100 outsiders), rank 1
  kept, ties member-first then original order (an exact-s-tie case only).

Policies: slots246 (shipped DP_SLOTS), rank2, ranks35, beatall(2/4/6 + gate), keep1.

dMRR accounting (per hidden molecule, MRR@25, truth by tc-key):
  present strata: for r >= 2 the leader is the builder's top non-truth candidate and the member
    set is fixed, so acceptance has ONE regime across r >= 2 (verified per query: same accepted
    set with the truth moved from rank 2 to 25); r = 1 (truth leader) keeps rank 1 under every
    policy -> dMRR 0. Per query compute the accepted inserts once, then simulate the truth's
    displacement for EVERY r in 1..25 (sequential slot-insert rule; eviction when pushed past 25).
    Stratum effect = pmf-weighted mean over ranks: rank1 delta(r=1); 2-5: {2:71/123, 3:34/123,
    4:9/123, 5:9/123} (an_gold s2); 6-25: r8_slots_model's fitted shape (w=1/(r-5)^exp, exp fit
    so band mean-RR <= .121).
  absent: dMRR = 1/slot if the truth is accepted else 0 (KEEP1: 1/new-rank if in the top-24).
  end-to-end = .490 d_r1 + .0846 d_25 + .0331 d_625 + .392 d_absent (budget.md s1 mix = the task's
    .49/.085/.033/.39). d_absent carries the proxy reach (P(truth in scored prefix | universe) =
    .304, an artefact of the depth-300 sampling); the board-reach line rescales it to
    Q = .865 x E[rescue | truth in prefix] (task range .85/.88 as sensitivity).

Inference: cluster bootstrap over the 125 queries (10k, rng(0)), percentile CIs; md5 fit/test halves.
Controls (project rule, 120 draws, rng(7), fit-selected within the 5-arm family; every arm must beat
the control median/p90):
  A random-signal null (primary): the deep stage runs with NOISE instead of signal — the CP-top-100
    outsider selection and the fused z are both iid random per draw, same slots/gates/truncation.
    This is the r8_slots control design (random deep ranks) ported to the end-to-end machinery; it
    is the control the arms must beat. (The shipped deep cell has no free lambda: s = z(cp)+z(v11)
    fixed 1:1, deep_cell.py line 364, so the control is signal-randomisation with family
    fit-selection.)
  B 2%-raw-score jitter (stability, reported): 2%-of-prefix-sd gaussian jitter on all five scorer
    raws, whole pipeline re-run per draw. The deep signal is strong enough to survive 2% noise, so
    arms TIE this control (it measures stability, not a null); the ideas3 +0.003 tie-convexity
    artefact cannot arise here (no ties in the deep z over ~125 candidates).

Sensitivities (supplement.py): sanpier builder; depth-2000 outsiders (r8_full.pkl, 52 shared
queries, same builder lists — first 300 verified nested); uniform 6-25 band shape.

Wrong-formula case (task item 3): impossible in this proxy by construction (pool = truth's formula,
leader in pool) — measured instead on the R5 bench_npc composite lists (guard lib_max < .825) in
wrong_formula.py: rate of leader-formula != truth-formula per truth-position band + cost estimate.
"""
import hashlib
import io
import json
import os
import sys

import numpy as np
import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
HERE = os.path.dirname(os.path.abspath(__file__))
W = os.path.abspath(os.path.join(HERE, '..', 'work'))
NBOOT = 10000
NJIT = 120
LAM = (0.48, 0.22, 0.16, 0.14)             # e160 blind fusion (list builder)
DP_DEPTH = 100                              # deep_cell DP_DEPTH
SLOTS = {'slots246': (2, 4, 6), 'rank2': (2,), 'ranks35': (3, 5), 'beatall': (2, 4, 6)}
POLICIES = list(SLOTS) + ['keep1']
MIX = dict(r1=0.490, b25=0.0846, b625=0.0331, absent=0.392)   # budget.md s1 (task .49/.085/.033/.39)
Q_BOARD = 0.865                             # r8/task board pool reach for absent truths
W25 = {2: 71 / 123, 3: 34 / 123, 4: 9 / 123, 5: 9 / 123}      # an_gold s2 within 2-5


def dpz(v):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    out = np.zeros_like(v)
    if ok.sum() > 1 and v[ok].std() > 1e-12:
        out[ok] = (v[ok] - v[ok].mean()) / v[ok].std()
    return out


def band625_shape():
    """r8_slots_model fitted 6-25 shape: w=1/(r-5)^exp, exp fit so sum(w_r/r) <= .121."""
    for exp in np.arange(0.5, 3.0, 0.005):
        w = 1 / (np.arange(6, 26) - 5) ** exp
        w = w / w.sum()
        if (w / np.arange(6, 26)).sum() <= 0.121:
            break
    return dict(zip(range(6, 26), w.tolist()))


PMF625 = band625_shape()


def md5_half(qk):
    return 'fit' if int(hashlib.md5(str(qk).encode()).hexdigest(), 16) % 2 == 0 else 'test'


def load_universe(tc):
    rows = pd.read_pickle(os.path.join(W, 'r5_scores_300.pkl'))['rows']
    uni = []
    for r in rows:
        if len(r['keys']) < 26:
            continue
        keys = [str(k) for k in r['keys']]
        qk = str(r['qk'])
        t = keys.index(qk) if qk in keys else None
        uni.append(dict(qk=qk, keys=keys, tckeys=[tc[s] for s in r['smiles']],
                        smiles=[str(s) for s in r['smiles']], t=t,
                        v10=np.array(r['v10'], float), v9=np.array(r['v9'], float),
                        cp=np.array(r['cp'], float), v11=np.array(r['v11'], float),
                        san=np.array(r['san'], float), half=md5_half(qk)))
    return uni


def builder_order(u, scorer, kind='fusion'):
    if kind == 'fusion':
        s = (LAM[0] * dpz(scorer['v10']) + LAM[1] * dpz(scorer['v9'])
             + LAM[2] * dpz(scorer['cp']) + LAM[3] * dpz(scorer['v11']))
    else:
        s = dpz(scorer['san'])
    return list(np.argsort(-s, kind='stable'))


def deep_stage(u, list_rows, rng=None):
    """deep_cell _dp_job/_dp_decide on a proxy list (list_rows = prefix indices, leader first).
    rng given -> control A: random CP-100 outsider selection + random fused z (noise, no signal)."""
    cp, v11 = u['cp'], u['v11']
    ltc = {u['tckeys'][i] for i in list_rows}
    outs = [i for i in range(len(u['keys'])) if u['tckeys'][i] not in ltc]
    if rng is not None:
        if len(outs) > DP_DEPTH:
            top = list(rng.choice(len(outs), DP_DEPTH, replace=False))
            top = [outs[j] for j in top]
        else:
            top = list(outs)
    else:
        ocp = cp[outs]
        keep = sorted(range(len(outs)), key=lambda j: (-(ocp[j] if np.isfinite(ocp[j]) else -np.inf), j))[:DP_DEPTH]
        top = [outs[j] for j in keep]
    zset = list(list_rows) + top
    s = rng.standard_normal(len(zset)) if rng is not None else dpz(cp[zset]) + dpz(v11[zset])
    return zset, s, len(list_rows), top


def accept_slots(zset, s, nL, u, list_rows, slots, beat_all):
    ltc = {u['tckeys'][i] for i in list_rows}
    bar = max(s[1:nL]) if (beat_all and nL > 1) else -np.inf
    order = sorted(range(nL, len(s)), key=lambda i: -s[i])
    acc = []
    for i in order:
        if s[i] <= bar or len(acc) >= len(slots):
            break
        pidx = zset[i]
        k = u['tckeys'][pidx]
        if k in ltc:
            continue
        ltc.add(k)
        acc.append((pidx, slots[len(acc)]))
    return acc


def keep1_order(zset, s, nL, list_rows):
    """new ranks 2..25 = top-24 by s among members 2-25 u CP-top outsiders; rank 1 kept."""
    entries = []                     # (s, is_out, tie, prefix_idx)
    for j in range(1, nL):
        entries.append((s[j], 0, j, zset[j]))
    for i in range(nL, len(s)):
        entries.append((s[i], 1, i - nL, zset[i]))
    entries.sort(key=lambda e: (-e[0], e[1], e[2]))
    return [e[3] for e in entries[:24]]


def truth_rank_slots(acc, r):
    p = r
    for _, slot in acc:
        if p >= slot:
            p += 1
    return p


def mrr_at(rank):
    return 1.0 / rank if (rank is not None and 1 <= rank <= 25) else 0.0


def evaluate_query(u, builder='fusion', rng=None, order=None):
    """Per query per policy: present dMRR at every rank r=1..25 (in-prefix queries only),
    absent dMRR, diagnostics. rng given -> control A (random deep signal, same machinery).
    order = optional builder-order override (list of prefix indices, best first)."""
    if order is None:
        order = builder_order(u, u, builder)
    rest = [i for i in order if i != u['t']]
    out = {}
    inpref = u['t'] is not None
    if inpref:
        # present config, truth at rank r >= 2: the leader is the builder's top non-truth candidate
        # (the truth sits at 2..25). r = 1 (truth leader) keeps rank 1 under every policy -> dMRR 0.
        # The member SET {truth} u rest[:24] and the leader are the same for every r >= 2, and the
        # beat-all bar / KEEP1 union exclude only the leader -> one acceptance regime for all r >= 2.
        present_list = [rest[0], u['t']] + rest[1:24]          # truth at rank 2 (canonical order)
        zsetP, sP, nLP, topP = deep_stage(u, present_list, rng)
        if rng is None:
            inv_list = [rest[0]] + rest[1:24] + [u['t']]       # truth at rank 25 (invariance probe)
            zsetI, sI, nLI, _ = deep_stage(u, inv_list)
        else:
            zsetI, sI, nLI = zsetP, sP, nLP
        for pol in POLICIES:
            if pol == 'keep1':
                no = keep1_order(zsetP, sP, nLP, present_list)
                tr = next((pos for pos, pidx in enumerate(no, start=2) if pidx == u['t']), None)
                out[pol] = dict(present_new_mrr=mrr_at(tr), present_in=tr is not None,
                                present_new_rank=tr, n_acc=None)
            else:
                acc = accept_slots(zsetP, sP, nLP, u, present_list, SLOTS[pol], pol == 'beatall')
                out[pol] = dict(acc=acc, n_acc=len(acc))
                if rng is None:
                    acc2 = accept_slots(zsetI, sI, nLI, u, inv_list, SLOTS[pol], pol == 'beatall')
                    if sorted(pidx for pidx, _ in acc2) != sorted(pidx for pidx, _ in acc):
                        raise AssertionError(f'acceptance not rank-invariant: {u["qk"]} {pol}')
        for pol in POLICIES:
            if pol == 'keep1':
                new_mrr = out[pol]['present_new_mrr']
                out[pol]['dMRR_present'] = {r: (0.0 if r == 1 else new_mrr - 1.0 / r) for r in range(1, 26)}
            else:
                dm = {}
                for r in range(1, 26):
                    p = truth_rank_slots(out[pol]['acc'], r)
                    dm[r] = mrr_at(p) - 1.0 / r
                out[pol]['dMRR_present'] = dm
    absent_list = rest[:25]
    zsetA, sA, nLA, topA = deep_stage(u, absent_list, rng)
    for pol in POLICIES:
        out.setdefault(pol, {})
        if pol == 'keep1':
            no = keep1_order(zsetA, sA, nLA, absent_list)
            tr = next((pos for pos, pidx in enumerate(no, start=2) if pidx == u['t']), None)
            out[pol]['absent_dMRR'] = mrr_at(tr)
            out[pol]['absent_in'] = tr is not None
            out[pol]['absent_rank'] = tr
        else:
            acc = accept_slots(zsetA, sA, nLA, u, absent_list, SLOTS[pol], pol == 'beatall')
            tslot = next((slot for pidx, slot in acc if pidx == u['t']), None)
            out[pol]['absent_dMRR'] = mrr_at(tslot)
            out[pol]['absent_in'] = tslot is not None
            out[pol]['absent_slot'] = tslot
    out['n_out'] = len(topA)
    out['inpref'] = inpref
    return out


def strata_rows(evals):
    """Per query per policy: (d_r1, d_25, d_625, d_absent); NaN for missing present strata."""
    per = {pol: [] for pol in POLICIES}
    for e in evals:
        for pol in POLICIES:
            if e['inpref']:
                dm = e[pol]['dMRR_present']
                d_r1 = dm[1]
                d_25 = sum(W25[r] * dm[r] for r in (2, 3, 4, 5))
                d_625 = sum(PMF625[r] * dm[r] for r in range(6, 26))
            else:
                d_r1 = d_25 = d_625 = np.nan
            per[pol].append((d_r1, d_25, d_625, e[pol]['absent_dMRR']))
    return per


def main():
    tc = json.load(open(os.path.join(HERE, 'pool_tckeys.json')))
    uni = load_universe(tc)
    inpref = np.array([u['t'] is not None for u in uni])
    nq = len(uni)
    reach = float(inpref.mean())
    halves = pd.Series([u['half'] for u in uni]).value_counts().to_dict()
    print(f'universe: {nq} queries | halves {halves} | in-prefix {int(inpref.sum())} (reach {reach:.3f})')
    evals = [evaluate_query(u) for u in uni]
    A = {pol: np.array(strata_rows(evals)[pol], float) for pol in POLICIES}

    def e2e(idx):
        out = {}
        ip = inpref[idx]
        for pol in POLICIES:
            a = A[pol][idx]
            if ip.any():
                d_r1, d_25, d_625 = a[ip, 0].mean(), a[ip, 1].mean(), a[ip, 2].mean()
                resc_ip = a[ip, 3].mean()
            else:
                d_r1 = d_25 = d_625 = resc_ip = 0.0
            d_abs_proxy = a[:, 3].mean()
            d_abs_board = Q_BOARD * resc_ip
            out[pol] = dict(d_r1=d_r1, d_25=d_25, d_625=d_625, resc_ip=resc_ip,
                            d_abs_proxy=d_abs_proxy, d_abs_board=d_abs_board,
                            e2e_proxy=MIX['r1'] * d_r1 + MIX['b25'] * d_25 + MIX['b625'] * d_625 + MIX['absent'] * d_abs_proxy,
                            e2e_board=MIX['r1'] * d_r1 + MIX['b25'] * d_25 + MIX['b625'] * d_625 + MIX['absent'] * d_abs_board)
        return out

    all_idx = np.arange(nq)
    fit_idx = np.array([i for i, u in enumerate(uni) if u['half'] == 'fit'])
    test_idx = np.array([i for i, u in enumerate(uni) if u['half'] == 'test'])
    point, fit_pt, test_pt = e2e(all_idx), e2e(fit_idx), e2e(test_idx)

    rng = np.random.default_rng(0)
    boots = {pol: {'e2e_proxy': [], 'e2e_board': [], 'resc': []} for pol in POLICIES}
    for _ in range(NBOOT):
        e = e2e(rng.integers(0, nq, nq))
        for pol in POLICIES:
            boots[pol]['e2e_proxy'].append(e[pol]['e2e_proxy'])
            boots[pol]['e2e_board'].append(e[pol]['e2e_board'])
            boots[pol]['resc'].append(e[pol]['resc_ip'])

    # ---------------- control A: random-signal null (primary) ----------------
    jr = np.random.default_rng(7)
    ca_fam, ca_per_arm = [], {pol: [] for pol in POLICIES}
    for d in range(NJIT):
        cevals = [evaluate_query(u, rng=np.random.default_rng(jr.integers(0, 2 ** 31))) for u in uni]
        CA = {pol: np.array(strata_rows(cevals)[pol], float) for pol in POLICIES}

        def ce2e(idx):
            out = {}
            ip = inpref[idx]
            for pol in POLICIES:
                a = CA[pol][idx]
                if ip.any():
                    resc_ip = a[ip, 3].mean()
                    d_r1, d_25, d_625 = a[ip, 0].mean(), a[ip, 1].mean(), a[ip, 2].mean()
                else:
                    resc_ip = d_r1 = d_25 = d_625 = 0.0
                out[pol] = (MIX['r1'] * d_r1 + MIX['b25'] * d_25 + MIX['b625'] * d_625
                            + MIX['absent'] * Q_BOARD * resc_ip)
            return out
        ef, et, ea = ce2e(fit_idx), ce2e(test_idx), ce2e(all_idx)
        best = max(POLICIES, key=lambda pol: ef[pol])
        ca_fam.append(dict(fit=ef[best], test=et[best], all=ea[best], arm=best))
        for pol in POLICIES:
            ca_per_arm[pol].append(dict(fit=ef[pol], test=et[pol], all=ea[pol]))
        if (d + 1) % 30 == 0:
            print(f'control A {d + 1}/{NJIT}', flush=True)
    ca_all = np.array([x['all'] for x in ca_fam])
    ca_test = np.array([x['test'] for x in ca_fam])
    ca_med_all, ca_p90_all = float(np.median(ca_all)), float(np.percentile(ca_all, 90))
    ca_med_test, ca_p90_test = float(np.median(ca_test)), float(np.percentile(ca_test, 90))
    ca_wins = {}
    for x in ca_fam:
        ca_wins[x['arm']] = ca_wins.get(x['arm'], 0) + 1

    # ---------------- control B: 2% raw-score jitter (stability) ----------------
    jit_fam, jit_per_arm = [], {pol: [] for pol in POLICIES}
    score_keys = ('v10', 'v9', 'cp', 'v11', 'san')
    sds = [{k: float(np.std(u[k][np.isfinite(u[k])])) for k in score_keys} for u in uni]
    for d in range(NJIT):
        jevals = []
        for ui, u in enumerate(uni):
            ju = dict(u)
            for k in score_keys:
                fin = np.isfinite(u[k])
                j = u[k].copy()
                j[fin] += 0.02 * sds[ui][k] * jr.standard_normal(int(fin.sum()))
                ju[k] = j
            jevals.append(evaluate_query(ju))
        JA = {pol: np.array(strata_rows(jevals)[pol], float) for pol in POLICIES}

        def je2e(idx):
            out = {}
            ip = inpref[idx]
            for pol in POLICIES:
                a = JA[pol][idx]
                if ip.any():
                    resc_ip = a[ip, 3].mean()
                    d_r1, d_25, d_625 = a[ip, 0].mean(), a[ip, 1].mean(), a[ip, 2].mean()
                else:
                    resc_ip = d_r1 = d_25 = d_625 = 0.0
                out[pol] = (MIX['r1'] * d_r1 + MIX['b25'] * d_25 + MIX['b625'] * d_625
                            + MIX['absent'] * Q_BOARD * resc_ip)
            return out
        ef, et, ea = je2e(fit_idx), je2e(test_idx), je2e(all_idx)
        best = max(POLICIES, key=lambda pol: ef[pol])
        jit_fam.append(dict(fit=ef[best], test=et[best], all=ea[best], arm=best))
        for pol in POLICIES:
            jit_per_arm[pol].append(dict(fit=ef[pol], test=et[pol], all=ea[pol]))
        if (d + 1) % 30 == 0:
            print(f'control B {d + 1}/{NJIT}', flush=True)
    jf_all = np.array([x['all'] for x in jit_fam])
    jf_test = np.array([x['test'] for x in jit_fam])
    jmed_all, jp90_all = float(np.median(jf_all)), float(np.percentile(jf_all, 90))
    jmed_test, jp90_test = float(np.median(jf_test)), float(np.percentile(jf_test, 90))
    wins = {}
    for x in jit_fam:
        wins[x['arm']] = wins.get(x['arm'], 0) + 1

    # ---------------- report ----------------
    rows = []
    for pol in POLICIES:
        bp = np.array(boots[pol]['e2e_board'])
        bpp = np.array(boots[pol]['e2e_proxy'])
        p = point[pol]
        nacc = [e[pol]['n_acc'] for e in evals if e['inpref'] and e[pol].get('n_acc') is not None]
        rows.append(dict(
            arm=pol, n_acc_ip=round(float(np.mean(nacc)), 2) if nacc else 0.0,
            resc_ip=round(p['resc_ip'], 4), d25=round(p['d_25'], 5), d625=round(p['d_625'], 5),
            e2e_proxy=round(p['e2e_proxy'], 5),
            e2e_proxy_CI=f"[{np.percentile(bpp, 2.5):+.5f},{np.percentile(bpp, 97.5):+.5f}]",
            e2e_board=round(p['e2e_board'], 5),
            e2e_board_CI=f"[{np.percentile(bp, 2.5):+.5f},{np.percentile(bp, 97.5):+.5f}]",
            fit_board=round(fit_pt[pol]['e2e_board'], 5), test_board=round(test_pt[pol]['e2e_board'], 5),
            ctlA_med=round(ca_med_all, 5), ctlA_p90=round(ca_p90_all, 5),
            beats_ctlA=bool(p['e2e_board'] > ca_p90_all and p['e2e_board'] > ca_med_all),
            ctlB_med=round(jmed_all, 5), ctlB_p90=round(jp90_all, 5)))
    T = pd.DataFrame(rows)
    pd.set_option('display.width', 300)
    print(T.to_string(index=False))
    print(f'\ncontrol A (random deep signal, {NJIT} draws): all med {ca_med_all:+.5f} p90 {ca_p90_all:+.5f} | '
          f'test med {ca_med_test:+.5f} p90 {ca_p90_test:+.5f} | fit-wins {ca_wins}')
    print(f'control B (2% raw jitter, {NJIT} draws): all med {jmed_all:+.5f} p90 {jp90_all:+.5f} | '
          f'test med {jmed_test:+.5f} p90 {jp90_test:+.5f} | fit-wins {wins}')
    print(f'absent-bucket rescue | in-prefix (point): ' +
          ' '.join(f"{pol} {point[pol]['resc_ip']:.4f}" for pol in POLICIES))
    json.dump(dict(reach=reach, n_universe=nq, n_inpref=int(inpref.sum()), mix=MIX, q_board=Q_BOARD,
                   point=point, fit=fit_pt, test=test_pt,
                   boot={pol: {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
                               for k, v in boots[pol].items()} for pol in POLICIES},
                   control_A=dict(n=NJIT, all_med=ca_med_all, all_p90=ca_p90_all,
                                  test_med=ca_med_test, test_p90=ca_p90_test, wins=ca_wins,
                                  per_arm=ca_per_arm),
                   control_B=dict(n=NJIT, all_med=jmed_all, all_p90=jp90_all,
                                  test_med=jmed_test, test_p90=jp90_test, wins=wins,
                                  per_arm=jit_per_arm),
                   pmf625=PMF625, w25=W25),
              open(os.path.join(HERE, 'results.json'), 'w'), indent=1, default=float)
    T.to_csv(os.path.join(HERE, 'arm_table.csv'), index=False)
    print('\nwrote results.json, arm_table.csv')


if __name__ == '__main__':
    main()
