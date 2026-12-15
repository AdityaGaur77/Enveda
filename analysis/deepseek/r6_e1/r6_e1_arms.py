"""R6-E1 stage 2: adjudication arms on the per-spectrum score pickles.

Baseline pair per molecule = top-2 of the board-proxy baseline
  bench_mix: z(nn mean-over-spectra) + z(gl fill-min) + z(pop)
  panel:     z(nn mean-over-spectra) of one checkpoint (degenerate for the mean arm by
             construction: the pair IS the mean's order, so the mean arm cannot fire;
             the interesting panel configurations are the CROSS runs, where the pair
             comes from one checkpoint and the votes from the other).
Vote arms consume per-spectrum deltas d_s = score_rank2 - score_rank1 (E1's b_minus_a),
grouped by the deployed (pol, adduct, CE-bin) condition (singleton groups on both benches):
  e1_as_deployed  min_groups=2, win_frac=2/3, per-group median
  mean            fires iff mean(d) > 0
  single_group    min_groups=1, win_frac=2/3
  strict_mg3_f1   min_groups=3, win_frac=1.0
  n_weighted      fires iff sum_g n_paired_g * median_g > 0  (= mean on singleton groups)
  loose_mg2_f05   min_groups=2, win_frac=0.5
  gate+mean       deployed gate AND mean(d) > 0
  e1_tau{T}       deployed gate but a group votes B only when its median > T (fit-selected T)
Jitter control: N(0, sigma) on EVERY per-spectrum score, whole pipeline recomputed
  (masked mean -> z -> pair -> deltas -> same arm), 100 draws per sigma, sigma fit-selected
  on the md5-fit half, reported on the md5-test half.
"""
import hashlib
import json
import pickle
from collections import Counter

import numpy as np

ROOT = r'C:/Users/adity/Downloads/Enveda'
OUT = f'{ROOT}/analysis/deepseek/r6_e1'

_src = open(f'{ROOT}/analysis/outside/r1208b_casmi26-e1-multispectrum-adjudication-541/cell_39.py', encoding='utf-8').read()
_ns = {'math': __import__('math'), 're': __import__('re'), 'statistics': __import__('statistics')}
exec(_src[_src.index('def _finite_number'):_src.index('def e1_pool')], _ns)
_condition = _ns['_condition']

SIGMAS = (0.05, 0.1, 0.2, 0.4, 0.8)
TAUS = (0.0, 0.02, 0.05, 0.1, 0.2, 0.4)
N_DRAWS = 100


def half(mid):
    return int(hashlib.md5(str(mid).encode()).hexdigest(), 16) & 1   # 0 = fit, 1 = test


def z(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / (v.std() + 1e-9)


def load(tag):
    with open(f'{OUT}/scores_{tag}.pkl', 'rb') as fh:
        return pickle.load(fh)


def build_groups(conds):
    g = {}
    for j, c in enumerate(conds):
        cc = _condition({'ionization_mode': c[0], 'adduct': c[1], 'collision_energy_ev': list(c[2])})
        if cc is None:
            continue
        g.setdefault(cc, []).append(j)
    return g


def arm_fire(d, groups, kind, min_groups=2, win_frac=2 / 3, tau=0.0):
    if kind == 'mean':
        return bool(np.mean(d) > 0)
    if kind == 'n_weighted':
        return bool(sum(len(idx) * float(np.median(d[idx])) for idx in groups.values()) > 0)
    wins = n_valid = 0
    for idx in groups.values():
        med = float(np.median(d[idx]))
        if not np.isfinite(med):
            continue
        n_valid += 1
        if med > tau:
            wins += 1
    return n_valid >= min_groups and n_valid > 0 and wins / n_valid >= win_frac


def base_of(m, mean_sc):
    cands = m['cands']
    if m['bench'] == 'bench_mix':
        gl = np.array([c['gl'] for c in cands], float)
        pop = np.array([c['pop'] for c in cands], float)
        if np.isfinite(gl).any():
            gl = np.where(np.isfinite(gl), gl, np.nanmin(gl[np.isfinite(gl)]))
            return z(mean_sc) + z(gl) + z(pop)
        return z(mean_sc) + z(pop)
    return z(mean_sc)


def molecule_rows(mols):
    rows = []
    for m in mols:
        sc = m['scores']
        mean_sc = sc.mean(axis=0)
        base = base_of(m, mean_sc)
        o = np.argsort(-base, kind='stable')
        a, b = int(o[0]), int(o[1])
        ti = next(i for i, c in enumerate(m['cands']) if c['truth'])
        truth_rank = 1 if ti == a else (2 if ti == b else 0)
        d = sc[:, b] - sc[:, a]
        groups = build_groups(m['conds'])
        rows.append(dict(mid=m['mid'], bench=m['bench'], split=m.get('split', ''),
                         d=d, groups=groups, truth_rank=truth_rank,
                         n_valid_groups=len(groups), h=half(m['mid']),
                         margin=float(base[a] - base[b]),
                         multi=any(len(v) > 1 for v in groups.values())))
    return rows


def evaluate(rows, kind, min_groups=2, win_frac=2 / 3, tau=0.0, gate_mean=False, subset=None):
    fired = fixed = broken = 0
    n_t2 = n_t1 = f_t2 = f_t1 = 0
    effects = []
    for r in rows:
        if subset is not None and not subset(r):
            effects.append(0.0)
            continue
        fire = arm_fire(r['d'], r['groups'], kind, min_groups, win_frac, tau)
        if fire and gate_mean:
            fire = bool(np.mean(r['d']) > 0)
        if r['truth_rank'] == 2:
            n_t2 += 1
            f_t2 += fire
        elif r['truth_rank'] == 1:
            n_t1 += 1
            f_t1 += fire
        if fire:
            fired += 1
            if r['truth_rank'] == 2:
                fixed += 1
                effects.append(0.5)
            elif r['truth_rank'] == 1:
                broken += 1
                effects.append(-0.5)
            else:
                effects.append(0.0)
        else:
            effects.append(0.0)
    eff = np.array(effects, float)
    return dict(fired=fired, fixed=fixed, broken=broken,
                precision=(fixed / fired if fired else None), dMRR=float(eff.mean()), effects=eff,
                sens=(f_t2 / n_t2 if n_t2 else None),          # P(fire | truth at rank 2)
                false_fire=(f_t1 / n_t1 if n_t1 else None),     # P(fire | truth at rank 1)
                n_t2=n_t2, n_t1=n_t1)


def boot_ci(effects, n=10000, rng=np.random.default_rng(0)):
    e = np.asarray(effects, float)
    if len(e) == 0 or e.std() == 0:
        m = e.mean() if len(e) else 0.0
        return (float(m), float(m))
    idx = rng.integers(0, len(e), (n, len(e)))
    ms = e[idx].mean(axis=1)
    return (float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5)))


# ------------------------------------------------------------------ vectorized jitter
class Padded:
    """Fixed-size views of a bench for vectorized full-pipeline jitter."""

    def __init__(self, mols, rows):
        self.M = len(mols)
        self.S = max(len(m['scores']) for m in mols)
        self.C = max(len(m['cands']) for m in mols)
        self.sc = np.zeros((self.M, self.S, self.C), np.float32)
        self.msk_s = np.zeros((self.M, self.S), bool)
        self.msk_c = np.zeros((self.M, self.C), bool)
        self.gl = np.full((self.M, self.C), np.nan, np.float32)
        self.pop = np.full((self.M, self.C), np.nan, np.float32)
        self.np_mix = np.array([m['bench'] == 'bench_mix' for m in mols])
        self.h = np.array([r['h'] for r in rows])
        self.single = np.array([not r['multi'] for r in rows])
        self.tr = np.zeros(self.M, np.int8) - 1
        for i, m in enumerate(mols):
            ns, nc = m['scores'].shape
            self.sc[i, :ns, :nc] = m['scores']
            self.msk_s[i, :ns] = True
            self.msk_c[i, :nc] = True
            for j, c in enumerate(m['cands']):
                if np.isfinite(c['gl']):
                    self.gl[i, j] = c['gl']
                if np.isfinite(c['pop']):
                    self.pop[i, j] = c['pop']
            a = rows[i]
            self.tr[i] = a['truth_rank']
        # multi-group molecules go through the exact loop path every draw
        self.loop_idx = [i for i in range(self.M) if not self.single[i]]
        self.loop_mols = [mols[i] for i in self.loop_idx]
        self.loop_rows = [rows[i] for i in self.loop_idx]

    def _z_masked(self, x):
        cnt = self.msk_c.sum(1, keepdims=True)
        mu = np.where(self.msk_c, x, 0.0).sum(1, keepdims=True) / np.maximum(cnt, 1)
        d2 = np.where(self.msk_c, (x - mu) ** 2, 0.0).sum(1, keepdims=True) / np.maximum(cnt, 1)
        return (x - mu) / np.sqrt(d2 + 1e-9)

    def run(self, sigma, rng, kind, min_groups, win_frac, tau, gate_mean=False, half_sel=None):
        if not hasattr(self, '_noise') or self._noise.shape != self.sc.shape:
            self._noise = np.empty(self.sc.shape, np.float32)
        self._noise[:] = rng.standard_normal(self.sc.shape)
        sc = self.sc + self._noise * np.float32(sigma)
        cnt_s = self.msk_s.sum(1, keepdims=True)
        mean_sc = np.where(self.msk_s[:, :, None], sc, 0.0).sum(1) / np.maximum(cnt_s, 1)
        base = self._z_masked(mean_sc)
        if self.np_mix.any():
            glmin = np.nanmin(np.where(self.msk_c, self.gl, np.nan), axis=1, keepdims=True)
            glf = np.where(np.isfinite(self.gl), self.gl, np.nan_to_num(glmin))
            base = base + np.where(self.np_mix[:, None], self._z_masked(glf), 0.0) \
                      + np.where(self.np_mix[:, None], self._z_masked(np.nan_to_num(self.pop)), 0.0)
        base = np.where(self.msk_c, base, -np.inf)
        order = np.argsort(-base, axis=1, kind='stable')
        a = order[:, 0]
        b = order[:, 1]
        mi = np.arange(self.M)[:, None]
        si = np.arange(self.S)[None, :]
        d = sc[mi, si, b[:, None]] - sc[mi, si, a[:, None]]   # [M, S] per-spectrum deltas
        d = np.where(self.msk_s, d, np.nan)
        with np.errstate(invalid='ignore'):
            dm = np.nanmean(d, axis=1)
        if kind == 'mean':
            fires = dm > 0
        elif kind == 'n_weighted':
            fires = np.nansum(np.nan_to_num(d), axis=1) > 0
        else:
            wins = np.nansum((d > tau).astype(float), axis=1)
            nv = self.msk_s.sum(1)
            frac = np.where(nv > 0, wins / np.maximum(nv, 1), 0.0)
            fires = (nv >= min_groups) & (frac >= win_frac)
        if gate_mean:
            fires = fires & (dm > 0)
        eff = np.where(fires & (self.tr == 2), 0.5, np.where(fires & (self.tr == 1), -0.5, 0.0))
        # exact loop path for multi-group molecules
        if self.loop_idx:
            lo_mols = self.loop_mols
            for k, i in enumerate(self.loop_idx):
                if half_sel is not None and self.h[i] != half_sel:
                    eff[i] = 0.0
                    continue
                m = lo_mols[k]
                r = self.loop_rows[k]
                sc2 = m['scores'] + rng.normal(0.0, sigma, m['scores'].shape).astype(np.float32)
                base2 = base_of(m, sc2.mean(axis=0))
                o = np.argsort(-base2, kind='stable')
                aa, bb = int(o[0]), int(o[1])
                d2 = sc2[:, bb] - sc2[:, aa]
                groups = r['groups']
                fire = arm_fire(d2, groups, kind, min_groups, win_frac, tau)
                if fire and gate_mean:
                    fire = bool(np.mean(d2) > 0)
                eff[i] = 0.5 if (fire and r['truth_rank'] == 2) else (-0.5 if (fire and r['truth_rank'] == 1) else 0.0)
        if half_sel is None:
            sel = np.ones(self.M, bool)
        else:
            sel = self.h == half_sel
        eff = eff[sel]
        return eff

    def fired_count(self, sigma, rng, kind, min_groups, win_frac, tau, gate_mean=False, half_sel=None):
        if not hasattr(self, '_noise') or self._noise.shape != self.sc.shape:
            self._noise = np.empty(self.sc.shape, np.float32)
        self._noise[:] = rng.standard_normal(self.sc.shape)
        sc = self.sc + self._noise * np.float32(sigma)
        cnt_s = self.msk_s.sum(1, keepdims=True)
        mean_sc = np.where(self.msk_s[:, :, None], sc, 0.0).sum(1) / np.maximum(cnt_s, 1)
        base = self._z_masked(mean_sc)
        if self.np_mix.any():
            glmin = np.nanmin(np.where(self.msk_c, self.gl, np.nan), axis=1, keepdims=True)
            glf = np.where(np.isfinite(self.gl), self.gl, np.nan_to_num(glmin))
            base = base + np.where(self.np_mix[:, None], self._z_masked(glf), 0.0) \
                      + np.where(self.np_mix[:, None], self._z_masked(np.nan_to_num(self.pop)), 0.0)
        base = np.where(self.msk_c, base, -np.inf)
        order = np.argsort(-base, axis=1, kind='stable')
        a, b = order[:, 0], order[:, 1]
        mi = np.arange(self.M)[:, None]
        si = np.arange(self.S)[None, :]
        d = np.where(self.msk_s, sc[mi, si, b[:, None]] - sc[mi, si, a[:, None]], np.nan)
        with np.errstate(invalid='ignore'):
            dm = np.nanmean(d, axis=1)
        if kind == 'mean':
            fires = dm > 0
        elif kind == 'n_weighted':
            fires = np.nansum(np.nan_to_num(d), axis=1) > 0
        else:
            wins = np.nansum((d > tau).astype(float), axis=1)
            nv = self.msk_s.sum(1)
            frac = np.where(nv > 0, wins / np.maximum(nv, 1), 0.0)
            fires = (nv >= min_groups) & (frac >= win_frac)
        if gate_mean:
            fires = fires & (dm > 0)
        for k, i in enumerate(self.loop_idx):
            m = self.loop_mols[k]
            r = self.loop_rows[k]
            sc2 = m['scores'] + rng.normal(0.0, sigma, m['scores'].shape).astype(np.float32)
            base2 = base_of(m, sc2.mean(axis=0))
            o = np.argsort(-base2, kind='stable')
            d2 = sc2[:, int(o[1])] - sc2[:, int(o[0])]
            fire = arm_fire(d2, r['groups'], kind, min_groups, win_frac, tau)
            if fire and gate_mean:
                fire = bool(np.mean(d2) > 0)
            fires[i] = fire
        sel = np.ones(self.M, bool) if half_sel is None else (self.h == half_sel)
        return int(fires[sel].sum())


ARMS = [
    ('e1_as_deployed', dict(kind='gate', min_groups=2, win_frac=2 / 3, tau=0.0, gate_mean=False)),
    ('mean', dict(kind='mean', min_groups=1, win_frac=1.0, tau=0.0, gate_mean=False)),
    ('single_group', dict(kind='gate', min_groups=1, win_frac=2 / 3, tau=0.0, gate_mean=False)),
    ('strict_mg3_f1', dict(kind='gate', min_groups=3, win_frac=1.0, tau=0.0, gate_mean=False)),
    ('n_weighted', dict(kind='n_weighted', min_groups=1, win_frac=1.0, tau=0.0, gate_mean=False)),
    ('loose_mg2_f05', dict(kind='gate', min_groups=2, win_frac=0.5, tau=0.0, gate_mean=False)),
    ('gate_plus_mean', dict(kind='gate', min_groups=2, win_frac=2 / 3, tau=0.0, gate_mean=True)),
]


def run_bench(tag, pairs=None, do_jitter=True, sink=None):
    """pairs: list of (rows, mols, label). Default: the checkpoint's own pairs."""
    if pairs is None:
        mols = load(tag)
        rows = molecule_rows(mols)
        pairs = [(rows, mols, tag)]
    results = {}
    for rows, mols, label in pairs:
        multi = [r for r in rows if r['n_valid_groups'] >= 2]
        base_rows = multi
        keep = [i for i, r in enumerate(rows) if r['n_valid_groups'] >= 2]
        base_mols = [mols[i] for i in keep]
        print(f'\n===== {label}: {len(rows)} molecules ({len(multi)} with >=2 E1 groups) =====')
        print('baseline truth rank dist (1/2/deeper):', dict(Counter(r['truth_rank'] for r in base_rows)))
        d_all = np.concatenate([r['d'] for r in base_rows])
        print(f'delta scale: pooled std {d_all.std():.3f}, median |d| {np.median(np.abs(d_all)):.3f}')
        m2 = np.concatenate([r['d'] for r in base_rows if r['truth_rank'] == 2])
        m1 = np.concatenate([r['d'] for r in base_rows if r['truth_rank'] == 1])
        m0 = np.concatenate([r['d'] for r in base_rows if r['truth_rank'] == 0])
        print(f'mean delta (rank2-truth rows) {np.mean(m2):+.3f} | (rank1-truth rows) {np.mean(m1):+.3f} | '
              f'(truth deeper) {np.mean(m0):+.3f} | P(spec vote favours rank2) '
              f't2 {np.mean(m2 > 0):.3f} t1 {np.mean(m1 > 0):.3f} t0 {np.mean(m0 > 0):.3f}')
        res = {}
        pad = Padded(base_mols, [rows[i] for i in keep])
        for name, cfg in ARMS:
            r = evaluate(base_rows, cfg['kind'], cfg['min_groups'], cfg['win_frac'], cfg['tau'], cfg['gate_mean'])
            lo, hi = boot_ci(r['effects'])
            fit = evaluate(base_rows, cfg['kind'], cfg['min_groups'], cfg['win_frac'], cfg['tau'],
                           cfg['gate_mean'], subset=lambda x: x['h'] == 0)
            test = evaluate(base_rows, cfg['kind'], cfg['min_groups'], cfg['win_frac'], cfg['tau'],
                            cfg['gate_mean'], subset=lambda x: x['h'] == 1)
            res[name] = dict(cfg={k: v for k, v in cfg.items() if k != 'kind'},
                             fired=r['fired'], fixed=r['fixed'], broken=r['broken'],
                             precision=r['precision'], dMRR=r['dMRR'], ci=[lo, hi],
                             fit_dMRR=fit['dMRR'], fit_fired=fit['fired'],
                             test_dMRR=test['dMRR'], test_fired=test['fired'],
                             sens=r['sens'], false_fire=r['false_fire'], n_t2=r['n_t2'], n_t1=r['n_t1'],
                             fires_per_400=400 * r['fired'] / len(base_rows))
            print(f"{name:16s} fired {r['fired']:5d} fix/break {r['fixed']:4d}/{r['broken']:4d} "
                  f"prec {'-' if r['precision'] is None else format(r['precision'], '.3f')} "
                  f"sens {'-' if r['sens'] is None else format(r['sens'], '.3f')} "
                  f"ffr {'-' if r['false_fire'] is None else format(r['false_fire'], '.3f')} "
                  f"dMRR {r['dMRR']:+.5f} CI [{lo:+.5f},{hi:+.5f}] fires/400 {res[name]['fires_per_400']:6.1f} "
                  f"fit {fit['dMRR']:+.5f} test {test['dMRR']:+.5f}")

        # tau family (fit-selected)
        tau_rows = {}
        for tau in TAUS:
            r = evaluate(base_rows, 'gate', 2, 2 / 3, tau)
            fit = evaluate(base_rows, 'gate', 2, 2 / 3, tau, subset=lambda x: x['h'] == 0)
            test = evaluate(base_rows, 'gate', 2, 2 / 3, tau, subset=lambda x: x['h'] == 1)
            tau_rows[tau] = dict(dMRR=r['dMRR'], fired=r['fired'], precision=r['precision'],
                                 fit_dMRR=fit['dMRR'], test_dMRR=test['dMRR'])
        print('  tau family: ' + '  '.join(f'tau{t:.2f}:{v["dMRR"]:+.4f}(f{v["fired"]})' for t, v in tau_rows.items()))
        best_tau = max(TAUS, key=lambda t: tau_rows[t]['fit_dMRR'])
        r = evaluate(base_rows, 'gate', 2, 2 / 3, best_tau)
        lo, hi = boot_ci(r['effects'])
        res['e1_tau_best'] = dict(tau=best_tau, fired=r['fired'], fixed=r['fixed'], broken=r['broken'],
                                  precision=r['precision'], dMRR=r['dMRR'], ci=[lo, hi],
                                  sens=r['sens'], false_fire=r['false_fire'], n_t2=r['n_t2'], n_t1=r['n_t1'],
                                  fit_dMRR=tau_rows[best_tau]['fit_dMRR'], test_dMRR=tau_rows[best_tau]['test_dMRR'],
                                  fires_per_400=400 * r['fired'] / len(base_rows))
        print(f"  BEST tau {best_tau}: dMRR {r['dMRR']:+.5f} CI [{lo:+.5f},{hi:+.5f}] "
              f"prec {'-' if r['precision'] is None else format(r['precision'], '.3f')}")

        # uncertainty-gated family: deployed gate AND baseline margin below a fit-selected quantile
        fit_margins = sorted(r['margin'] for r in base_rows if r['h'] == 0)
        mg_rows = {}
        for q in (0.25, 0.5, 0.75):
            thr = fit_margins[int(q * (len(fit_margins) - 1))]
            sel = lambda x, t=thr: x['margin'] < t
            r = evaluate(base_rows, 'gate', 2, 2 / 3, 0.0, subset=sel)
            fit = evaluate(base_rows, 'gate', 2, 2 / 3, 0.0, subset=lambda x, t=thr: x['h'] == 0 and x['margin'] < t)
            test = evaluate(base_rows, 'gate', 2, 2 / 3, 0.0, subset=lambda x, t=thr: x['h'] == 1 and x['margin'] < t)
            mg_rows[q] = dict(thr=thr, dMRR=r['dMRR'], fired=r['fired'], precision=r['precision'],
                              fit_dMRR=fit['dMRR'], test_dMRR=test['dMRR'])
            print(f"  e1_margin<{thr:.3f} (q{q:.2f}): fired {r['fired']:4d} fix/break {r['fixed']:3d}/{r['broken']:3d} "
                  f"prec {'-' if r['precision'] is None else format(r['precision'], '.3f')} "
                  f"dMRR {r['dMRR']:+.5f} fit {fit['dMRR']:+.5f} test {test['dMRR']:+.5f}")
        res['margin_family'] = mg_rows

        # jitter controls for the deployed gate and the mean arm
        if not do_jitter:
            results[label] = res
            continue
        for jname, jcfg in (('jitter_e1', ARMS[0][1]), ('jitter_mean', ARMS[1][1]),
                            ('jitter_gate_mean', ARMS[6][1]), ('jitter_tau', dict(ARMS[0][1], tau=best_tau))):
            per_sigma = {}
            for sigma in SIGMAS:
                fits, tests = [], []
                for draw in range(N_DRAWS):
                    rng = np.random.default_rng(1000 + draw)
                    e_fit = pad.run(sigma, rng, jcfg['kind'], jcfg['min_groups'], jcfg['win_frac'],
                                    jcfg['tau'], jcfg['gate_mean'], half_sel=0)
                    e_test = pad.run(sigma, rng, jcfg['kind'], jcfg['min_groups'], jcfg['win_frac'],
                                     jcfg['tau'], jcfg['gate_mean'], half_sel=1)
                    fits.append(float(e_fit.mean()))
                    tests.append(float(e_test.mean()))
                per_sigma[sigma] = dict(fit_mean=float(np.mean(fits)), test_mean=float(np.mean(tests)))
            best_sigma = max(SIGMAS, key=lambda s: per_sigma[s]['fit_mean'])
            res[jname] = dict(sigma=best_sigma, fit_dMRR=per_sigma[best_sigma]['fit_mean'],
                              test_dMRR=per_sigma[best_sigma]['test_mean'],
                              per_sigma={str(k): v for k, v in per_sigma.items()})
            print(f"  {jname}: best sigma {best_sigma} fit {res[jname]['fit_dMRR']:+.5f} "
                  f"test {res[jname]['test_dMRR']:+.5f}")
        results[label] = res
        if sink is not None:
            sink.update(results)
            with open(f'{OUT}/arms_results.json', 'w') as fh:
                json.dump(sink, fh, indent=1, default=float)
    return results


def panel_cross():
    """Pairs from one checkpoint's mean, votes from the other's per-spectrum scores."""
    bv, fi = load('panel_bv'), load('panel_final')
    assert [m['mid'] for m in bv] == [m['mid'] for m in fi]
    pairs = []
    for name, pair_src, vote_src in (('panel_cross_pairFinal_voteBV', fi, bv),
                                     ('panel_cross_pairBV_voteFinal', bv, fi)):
        mols = []
        rows = []
        for mp, mv in zip(pair_src, vote_src):
            assert [c['key'] for c in mp['cands']] == [c['key'] for c in mv['cands']]
            m = dict(mv)
            mols.append(m)
            mean_sc = mp['scores'].mean(axis=0)
            base = z(mean_sc)
            o = np.argsort(-base, kind='stable')
            a, b = int(o[0]), int(o[1])
            ti = next(i for i, c in enumerate(m['cands']) if c['truth'])
            d = mv['scores'][:, b] - mv['scores'][:, a]
            groups = build_groups(m['conds'])
            rows.append(dict(mid=m['mid'], bench=m['bench'], split=m.get('split', ''),
                             d=d, groups=groups, truth_rank=1 if ti == a else (2 if ti == b else 0),
                             n_valid_groups=len(groups), h=half(m['mid']),
                             margin=float(base[a] - base[b]),
                             multi=any(len(v) > 1 for v in groups.values())))
        pairs.append((rows, mols, name))
    return pairs


if __name__ == '__main__':
    out = {}
    for tag in ('bench_mix_bv', 'bench_npc_bv', 'panel_bv', 'panel_final'):
        try:
            out.update(run_bench(tag, sink=out))
        except FileNotFoundError as e:
            print(f'skip {tag}: {e}')
    try:
        out.update(run_bench('panel_cross', pairs=panel_cross(), do_jitter=False, sink=out))
    except FileNotFoundError as e:
        print(f'skip panel_cross: {e}')
    with open(f'{OUT}/arms_results.json', 'w') as fh:
        json.dump(out, fh, indent=1, default=float)
    print('\nsaved arms_results.json')
