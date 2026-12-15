"""AN_GEN bench: price anchor-generated candidates on the big_depth 100-truth bench.

Base harness = an_full_bench.py (same base list, same insert positions, same metrics):
  base_order  = top-25 distinct tier keys by the frozen sanpier model score
  arms insert 5 keys at output positions (2,4,6,8,10); mrr5 = 1/(2r) for r<=5; gain = 0.4*796/897*mrr5

Arms:
  shipped_cos4  the shipped analog cell (tier-only vote, cos**4, keys-only dedup)  [must reproduce an_full]
  gen5          the 5 inserted keys are generated products only (vote-ordered, identity-deduped)
  merged5       pool = tier rows + products under one vote ranking, top-5 new identities inserted
  ext5          shipped tier picks keep 2,4,6,8,10; products fill 12,14,16,18,20 (no displacement)

Reach/rank diagnostics (the task's primary ask):
  truth_generated  the truth's competition metric identity among the products
  truth_prank      the truth's rank among products under the vote score

Usage:
  py -3.14 -X utf8 analysis/deepseek/an_gen_bench.py --scenario warm --workers 12
  py -3.14 -X utf8 analysis/deepseek/an_gen_bench.py --scenario cold --workers 12
"""
import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
W = ROOT / 'analysis/deepseek/work'
NB_FILES = {'warm': 'analog_var_neighbors_2ad.parquet',
            'cold': 'an_cold_enveda_neighbors.parquet',
            'colder': 'an_cold2_neighbors.parquet'}
KEEP = 5
POS = (2, 4, 6, 8, 10)
Q = 796 / 897

_G = {}


def _init():
    import sys
    sys.path.insert(0, str(ROOT / 'analysis/deepseek'))
    import analog_bench as ab
    ab._init()
    _G['ab'] = ab
    from rdkit.Chem.MolStandardize import rdMolStandardize
    _G['te'] = rdMolStandardize.TautomerEnumerator()

    def metric_identity(smiles):
        """The frozen competition identity (formulainj/_frozen/cells/f47.py):
        (stereo-stripped tautomer-canonical InChIKey-14, heavy-atom composition)."""
        Chem = _G['ab']._W['Chem']
        try:
            m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
            if m is None:
                return None
            Chem.RemoveStereochemistry(m)
            key = Chem.MolToInchiKey(_G['te'].Canonicalize(m))[:14]
            counts = {}
            for atom in m.GetAtoms():
                sym = atom.GetSymbol()
                if sym != 'H':
                    counts[sym] = counts.get(sym, 0) + 1
            return (key, tuple(sorted(counts.items()))) if key else None
        except Exception:
            return None

    _G['metric_identity'] = metric_identity


def dedup(keys, scores, top=None):
    best = {}
    for i, k in enumerate(keys):
        v = float(scores[i])
        if not np.isfinite(v):
            continue
        if k not in best or v > best[k]:
            best[k] = v
    order = sorted(best, key=lambda k: (-best[k], k))
    return order[:top] if top else order


def merged_rank(base_keys, new_entries, positions, truth, truth_ident=None):
    """1-based output rank of the truth after inserting new_entries[j] at positions[j] (an_full
    semantics).  new_entries items are either tier keys (str, matched by raw key == truth, the
    an_full convention) or ('G', smiles, ident) products (matched by competition metric identity,
    because a product with the truth's identity IS the truth for the metric)."""
    tgt = None
    ib = j = 0
    for pos in range(1, 26):
        if j < len(new_entries) and positions[j] == pos:
            e = new_entries[j]
            hit = False
            if isinstance(e, tuple):
                hit = e[0] == 'G' and truth_ident is not None and e[2] == truth_ident
            else:
                hit = e == truth
            if hit and tgt is None:      # the metric keeps the FIRST occurrence of an identity
                tgt = pos
            j += 1
        elif ib < len(base_keys):
            if base_keys[ib] == truth and tgt is None:
                tgt = pos
            ib += 1
        else:
            break
    return tgt


def job(task):
    t0 = time.time()
    ab = _G['ab']
    torch = ab._W['torch']
    Chem, gen = ab._W['Chem'], ab._W['gen']
    mi = _G['metric_identity']
    key, mass, spectra, anchors, prod_rows, truth_id = task
    lo, hi, smis = ab._window(float(mass))
    n_rows = len(smis)
    if not n_rows:
        return dict(key=key, error='empty window', secs=time.time() - t0)
    keys = [ab._W['ik'][lo + i].decode('ascii', 'ignore') for i in range(n_rows)]
    cfg, model = ab._W['cfg'], ab._W['model']

    # ---- base list: frozen model score over the window (identical to an_full_bench) ----
    p_records = []
    for s in spectra[:3]:
        p, n = ab._W['peaks'](s['mzs'], s['intensities'], s['precursor_mz'], cfg['max_peaks'])
        m, a = ab._W['metadata'](s['precursor_mz'], s.get('adduct', ''), s.get('ionization_mode', ''),
                                 s.get('collision_energy'))
        p_records.append((p, n, m, a))
    with torch.inference_mode():
        zs, ps = [], []
        for start in range(0, len(p_records), 64):
            b = p_records[start:start + 64]
            t = [torch.as_tensor(np.array([r[j] for r in b])) for j in range(4)]
            zq_, pq_ = model.encode_spectra(t[0].float(), t[1].long(), t[2].float(), t[3].long())
            zs.append(zq_)
            ps.append(pq_)
        zq = torch.cat(zs).mean(0)
        pq = torch.cat(ps).mean(0)

    E = np.zeros((n_rows, cfg['fp_bits']), np.float32)
    ok = np.zeros(n_rows, bool)
    for i, s in enumerate(smis):
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        Chem.RemoveStereochemistry(mol)
        E[i] = gen.GetFingerprintAsNumPy(mol)
        ok[i] = True
    scores = np.full(n_rows, -np.inf, np.float64)
    with torch.inference_mode():
        for start in range(0, n_rows, 1024):
            ix = np.where(ok[start:start + 1024])[0] + start
            if not len(ix):
                continue
            fp = torch.as_tensor(E[ix], dtype=torch.float32)
            s = (model.encode_molecules(fp) @ zq) / cfg['temperature']
            s = s + cfg['fp_score_weight'] * (fp @ pq) / cfg['fp_bits']
            scores[ix] = s.cpu().numpy()

    finite = np.isfinite(scores)
    base_order = dedup(keys, scores, top=25)
    base_set = set(base_order)
    out = dict(key=key, n_rows=n_rows,
               rank_model=(base_order.index(key) + 1 if key in base_order else None),
               n_analog=len(anchors), secs=0.0)
    arms = {}

    # ---- anchor vote (shipped semantics: max_j modcos_j**4 * Tanimoto, top-5 anchors) ----
    if len(anchors):
        A = np.zeros((len(anchors), cfg['fp_bits']), np.float32)
        mc = np.zeros(len(anchors), np.float64)
        aok = np.zeros(len(anchors), bool)
        for j, (smi, c) in enumerate(anchors):
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            Chem.RemoveStereochemistry(mol)
            A[j] = gen.GetFingerprintAsNumPy(mol)
            mc[j] = max(0.0, float(c))
            aok[j] = True
        A, mc = A[aok], mc[aok]
        if len(A):
            sumE = E.sum(1, dtype=np.float64)
            sumA = A.sum(1, dtype=np.float64)
            ix = np.where(ok)[0]
            inter = E[ix] @ A.T
            T = np.clip(inter.astype(np.float64) / (sumE[ix, None] + sumA[None, :] - inter + 1e-9), 0.0, 1.0)
            sv = mc ** 4
            cols = np.argsort(-sv, kind='stable')[:5]
            amax = np.full(n_rows, -np.inf, np.float64)
            amax[ix] = (T[:, cols] * sv[None, cols]).max(1)

            # shipped arm: tier-only, keys-only dedup (exact an_full semantics)
            cand = dedup(keys, amax)
            new_ship = [c for c in cand if c not in base_set][:5]
            arms['shipped_cos4'] = merged_rank(base_order, new_ship, POS, key)

            # ---- products: dedupe, fingerprint, vote score ----
            seen_p = set()
            prods = []
            for r in prod_rows:
                if r['psmi'] in seen_p:
                    continue
                seen_p.add(r['psmi'])
                prods.append(r)
            P_ident = [mi(r['psmi']) for r in prods]
            P_fps = np.zeros((len(prods), cfg['fp_bits']), np.float32)
            P_ok = np.zeros(len(prods), bool)
            for i, r in enumerate(prods):
                mol = Chem.MolFromSmiles(r['psmi'])
                if mol is None:
                    continue
                Chem.RemoveStereochemistry(mol)
                P_fps[i] = gen.GetFingerprintAsNumPy(mol)
                P_ok[i] = True
            pscore = np.full(len(prods), -np.inf, np.float64)
            if P_ok.any():
                ixP = np.where(P_ok)[0]
                sumP = P_fps.sum(1, dtype=np.float64)
                interP = P_fps[ixP] @ A.T
                TP = np.clip(interP.astype(np.float64) / (sumP[ixP, None] + sumA[None, :] - interP + 1e-9), 0.0, 1.0)
                pscore[ixP] = (TP[:, cols] * sv[None, cols]).max(1)

            # ---- reach / rank of the truth among the products ----
            reach = dict(n_products=int(len(prods)), n_scored=int(P_ok.sum()),
                         truth_generated=False)
            tpos = [i for i, ident in enumerate(P_ident) if ident is not None and ident == truth_id]
            if tpos:
                best_t = max(tpos, key=lambda i: pscore[i])
                orderP = np.argsort(-pscore, kind='stable')
                pos = int(np.where(orderP == best_t)[0][0]) + 1
                reach.update(truth_generated=True, truth_prank=pos,
                             truth_pscore=float(pscore[best_t]), truth_edit=str(prods[best_t]['edit']),
                             truth_gen_anchor=int(prods[best_t]['prank']))
            # the best product (what gen5 would insert first)
            orderP = np.argsort(-pscore, kind='stable')
            topP = [i for i in orderP if np.isfinite(pscore[i])][:5]

            # base-list identities: canonical identity of the 25 listed tier rows
            base_ident = set()
            key2rows = {}
            for i, k2 in enumerate(keys):
                key2rows.setdefault(k2, []).append(i)
            for k2 in base_order:
                for i in key2rows.get(k2, []):
                    ident = mi(smis[i])
                    if ident:
                        base_ident.add(ident)
                        base_ident.add(ident[0])
                        break

            def in_base(ident):
                return ident is None or ident in base_ident or (ident and ident[0] in base_ident)

            # gen5: products only
            new_gen, seen = [], set()
            for i in topP:
                ident = P_ident[i]
                if in_base(ident) or ident in seen or (ident and ident[0] in seen):
                    continue
                seen.add(ident)
                if ident:
                    seen.add(ident[0])
                new_gen.append(('G', prods[i]['psmi'], ident))
            arms['gen5'] = merged_rank(base_order, new_gen, POS, key, truth_id)
            out['n_new_gen'] = len(new_gen)

            # merged5: tier rows + products under one vote ranking
            merged = [('T', int(i), float(amax[i])) for i in np.argsort(-amax, kind='stable')
                      if np.isfinite(amax[i])]
            merged += [('P', int(i), float(pscore[i])) for i in np.argsort(-pscore, kind='stable')
                       if np.isfinite(pscore[i])]
            merged.sort(key=lambda x: (-x[2], x[0], x[1]))
            new_m, seen = [], set()
            for kind, i, sc in merged:
                if len(new_m) >= 5:
                    break
                if kind == 'T':
                    k2 = keys[i]
                    if k2 in base_set or k2 in seen:
                        continue
                    ident = mi(smis[i])
                    if in_base(ident) or (ident and (ident in seen or ident[0] in seen)):
                        continue
                    seen.add(k2)
                    if ident:
                        seen.add(ident)
                        seen.add(ident[0])
                    new_m.append(k2)
                else:
                    ident = P_ident[i]
                    if in_base(ident) or (ident and (ident in seen or ident[0] in seen)):
                        continue
                    seen.add(ident)
                    if ident:
                        seen.add(ident[0])
                    new_m.append(('G', prods[i]['psmi'], ident))
            arms['merged5'] = merged_rank(base_order, new_m, POS, key, truth_id)
            out['n_new_merged'] = len(new_m)

            # ext5: shipped tier picks keep 2,4,6,8,10; products fill 12,14,16,18,20 (no displacement)
            ext_positions = (2, 4, 6, 8, 10, 12, 14, 16, 18, 20)
            ext_new = list(new_ship)
            seen_ext = {k2 for k2 in ext_new}
            seen_ext |= base_set
            for i in topP:
                if len(ext_new) >= 10:
                    break
                ident = P_ident[i]
                if in_base(ident) or ident in seen_ext or (ident and ident[0] in seen_ext):
                    continue
                seen_ext.add(ident)
                if ident:
                    seen_ext.add(ident[0])
                ext_new.append(('G', prods[i]['psmi'], ident))
            arms['ext5'] = merged_rank(base_order, ext_new, ext_positions, key, truth_id)
            out['n_new_ext'] = len(ext_new)
            out['best_product_score'] = float(pscore[topP[0]]) if topP else None
            out['truth_amax_tier'] = None
            trow = [i for i, k2 in enumerate(keys) if k2 == key]
            if trow and np.isfinite(amax[trow[0]]):
                out['truth_amax_tier'] = float(amax[trow[0]])
    out['arms'] = arms
    out['reach'] = reach if len(anchors) else dict(n_products=0, n_scored=0, truth_generated=False)
    out['secs'] = round(time.time() - t0, 1)
    return out


def rank_metrics(r):
    r = np.asarray(r, np.float64)
    m5 = np.where(r <= 5, 1 / (2 * np.maximum(r, 1)), 0.0)
    m25 = np.where(r <= 25, 1 / np.maximum(r, 1), 0.0)
    return dict(n=int(np.sum(r <= 25)), top1=float(np.mean(r == 1)), top5=float(np.mean(r <= 5)),
                top25=float(np.mean(r <= 25)), mrr5=float(m5.mean()), mrr25=float(m25.mean()),
                gain=float(0.4 * Q * m5.mean()))


def boot_pair(a, b, n_boot=4000, seed=11):
    rng = np.random.default_rng(seed)
    n = len(a)
    idx = rng.integers(0, n, (n_boot, n))

    def m5(r):
        r = np.where(np.isnan(r), np.inf, r)
        return np.where(r <= 5, 1 / (2 * np.maximum(r, 1)), 0.0)

    def m25(r):
        r = np.where(np.isnan(r), np.inf, r)
        return np.where(r <= 25, 1 / np.maximum(r, 1), 0.0)

    out = {}
    for name, fn in (('mrr5', m5), ('mrr25', m25)):
        da, db = fn(a), fn(b)
        d = (da[idx] - db[idx]).mean(1)
        out[name] = dict(mean=float(da.mean() - db.mean()),
                         lo95=float(np.quantile(d, 0.025)), hi95=float(np.quantile(d, 0.975)),
                         p_le0=float((d <= 0).mean()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenario', default='warm', choices=list(NB_FILES))
    ap.add_argument('--workers', type=int, default=12)
    a = ap.parse_args()
    out_path = W / f'an_gen_{a.scenario}.json'

    pop = pd.read_parquet(W / 'big_depth_population.parquet')
    sp = pd.read_parquet(W / 'big_depth_tims_spectra.parquet')
    cols = ['inchikey14', 'adduct', 'ionization_mode', 'precursor_mz', 'collision_energy_ev',
            'ms2_mzs', 'ms2_normalized_intensities']
    sp = sp[cols].copy()
    sp['inchikey14'] = sp.inchikey14.astype(str)
    by = {}
    for r in sp.itertuples(index=False):
        by.setdefault(r.inchikey14, []).append(dict(
            mzs=r.ms2_mzs, intensities=r.ms2_normalized_intensities,
            precursor_mz=float(r.precursor_mz), adduct=r.adduct,
            ionization_mode=r.ionization_mode, collision_energy=r.collision_energy_ev))

    nb = pd.read_parquet(W / NB_FILES[a.scenario]).sort_values(['key', 'prank'])
    ana = {}
    for r in nb.itertuples(index=False):
        ana.setdefault(str(r.key), []).append((str(r.smiles), float(r.modcos)))
    ana = {k: v[:KEEP] for k, v in ana.items()}

    ts = pd.read_csv(W / 'an_gen_truth_smiles.csv').set_index('key')['smiles'].to_dict()
    _init()
    mi = _G['metric_identity']
    truth_ids = {str(k): mi(str(s)) for k, s in ts.items()}

    prods = pd.read_parquet(W / f'an_gen_products_{a.scenario}.parquet')
    prod_by = {}
    if len(prods):
        for r in prods.itertuples(index=False):
            prod_by.setdefault(str(r.key), []).append(dict(psmi=str(r.psmi), prank=int(r.prank),
                                                           modcos=float(r.modcos), edit=str(r.edit)))

    tasks = [(str(r.key), float(r.mass), by[str(r.key)], ana.get(str(r.key), []),
              prod_by.get(str(r.key), []), truth_ids.get(str(r.key)))
             for r in pop.itertuples(index=False) if str(r.key) in by]
    print(f'scenario {a.scenario}: tasks {len(tasks)}, with anchors {sum(1 for t in tasks if t[3])}, '
          f'with products {sum(1 for t in tasks if t[4])}, workers {a.workers}', flush=True)

    t0 = time.time()
    with Pool(a.workers, initializer=_init) as P:
        res = P.map(job, tasks, chunksize=1)
    df = pd.DataFrame(res)
    sec = time.time() - t0
    print('wall', round(sec, 1), flush=True)
    if 'error' in df:
        print(df[df.error.notna()][['key', 'error']].to_string())

    arm_names = sorted({k for d in df.arms if isinstance(d, dict) for k in d})
    wide = pd.DataFrame({c: df.arms.apply(lambda d: (d.get(c) if isinstance(d, dict) else None))
                         for c in arm_names})
    wide.insert(0, 'rank_model', df.rank_model.astype(float))
    wide.insert(1, 'key', df.key)

    summary = {c: rank_metrics(wide[c].astype(float).values) for c in ['rank_model'] + arm_names}
    print('\nbase model mrr5 %.5f mrr25 %.5f' % (summary['rank_model']['mrr5'], summary['rank_model']['mrr25']))
    print('arm             top1  top5  top25  mrr5     gain     mrr25')
    for c in ['rank_model'] + arm_names:
        s = summary[c]
        print(f"  {c:14s} {s['top1']:.2f}  {s['top5']:.2f}  {s['top25']:.2f}  {s['mrr5']:.5f}  {s['gain']:+.5f}  {s['mrr25']:.5f}")

    if 'shipped_cos4' in arm_names:
        base_r = wide['shipped_cos4'].astype(float).values
        boots = {}
        for c in arm_names:
            r = wide[c].astype(float).values
            boots[c] = dict(vs_shipped=boot_pair(r, base_r),
                            vs_model=boot_pair(r, wide['rank_model'].astype(float).values))
        print('\npaired vs shipped_cos4')
        for c in arm_names:
            v = boots[c]['vs_shipped']['mrr5']
            v25 = boots[c]['vs_shipped']['mrr25']
            print(f"  {c:14s} dmrr5 {v['mean']:+.5f} [{v['lo95']:+.5f},{v['hi95']:+.5f}] p<=0 {v['p_le0']:.3f}"
                  f"   dMRR25 {v25['mean']:+.5f} [{v25['lo95']:+.5f},{v25['hi95']:+.5f}]")
    else:
        boots = {}

    rx = pd.DataFrame([d for d in df.reach if isinstance(d, dict)])
    if len(rx):
        rx.insert(0, 'key', df.key)
    n_gen = int(rx.truth_generated.sum()) if len(rx) else 0
    print(f'\nREACH ({a.scenario}): queries with products {int((rx.n_products > 0).sum())}/{len(rx)}, '
          f'truth generated {n_gen}/{len(rx)}')
    if len(rx) and 'truth_prank' in rx and rx.truth_prank.notna().any():
        tp = rx.truth_prank.dropna()
        print('truth rank among products: p50', float(tp.median()), '| top1', int((tp <= 1).sum()),
              '| top5', int((tp <= 5).sum()), '| n =', len(tp))

    out = dict(n_tasks=len(df), wall_secs=sec, workers=a.workers, scenario=a.scenario,
               nb=NB_FILES[a.scenario], summary=summary, boot=boots,
               rows=wide.to_dict('records'), reach=rx.to_dict('records') if len(rx) else [],
               secs_mean=float(df.secs.mean()))
    out_path.write_text(json.dumps(out, indent=2, default=str), encoding='utf-8')
    print('saved', out_path)


if __name__ == '__main__':
    main()
