"""RUN B v2: replicate the deployed VT channel for
  (a) calibration: 3 real vt_lists.json records (validates bank / z / window / fz), and
  (b) the panel 'structure_removed_from_pool' (dbdrop) molecules whose truth is in NO candidate list
      (the leak-free class-3 simulation): is the truth in the regenerated VT window, at what channel
      rank, and would the a511 merge rule (kmax 1, c1 1.5, fill [3,8]) insert it?

Deployed cfg replicated: W_TF=0, W_NP=0, W_LP unknown -> 0, K=50, ERR window [-3.0, +4.6] ppm.
Leak status: window generation is model-free; fz/rank use the FPNet bank (competition-train trained).

Outputs: analysis/deepseek/out_class3/channel_calib.json, channel_panel.json
"""
import importlib.util
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vt_lib as L  # noqa: E402

ROOT = L.ROOT
PB = os.path.join(ROOT, "ext", "dmitriigluzdov__casmi26-natural-product-panel-benchmark")
T0 = time.time()
ERR_LO, ERR_HI = -3.0, 4.6
K_KEEP = 50
C1, FILL0, FILLN = 1.5, 3, 8


def load_vt_core():
    spec = importlib.util.spec_from_file_location(
        "dec_vt_core", os.path.join(ROOT, "ref_notebooks", "dec_vt_core.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


vc = load_vt_core()


def load_bank():
    sys.path.insert(0, os.path.join(ROOT, "ext", "ahmedberatozer__casmi26-v3-models", "code"))
    from casmi import fpnet
    import torch
    v3 = os.path.join(ROOT, "ext", "ahmedberatozer__casmi26-v3-models")
    bits = np.load(os.path.join(L.V2POOL, "fp_bits.npy"))
    fold0 = None
    for cand in [os.path.join(ROOT, "ext", "ahmedberatozer__casmi26-v4b-models", "fpnet_0.pt"),
                 os.path.join(ROOT, "ext", "ahmedberatozer__casmi26-fpnet-full1", "fpnet_full1.pt")]:
        if os.path.isfile(cand):
            ck = torch.load(cand, map_location="cpu", weights_only=False)
            if ck.get("nbits") == len(bits):
                fold0 = cand
                break
    assert fold0, "no fold0 with matching nbits"
    bank = fpnet.ModelBank([os.path.join(v3, "fpnet_0.pt"), os.path.join(v3, "fpnet_1.pt"), fold0],
                           device="cpu")
    assert bank.nbits == len(bits)
    print(f"bank loaded nbits={bank.nbits} ({time.time()-T0:.0f}s)", flush=True)
    return bank, bits


class WindowGen:
    """vt0 rows inside the precursor window: one-step derivatives of pool structures."""

    def __init__(self, pm):
        self.mass = pm.mass.values.astype(np.float64)
        assert np.all(np.diff(self.mass) >= 0)
        self.smiles = pm.smiles.values
        self.keys = pm.key.values
        self.tbl = L.table()[:46]
        self._cache = {}

    def _mol(self, i):
        m = self._cache.get(i)
        if m is None:
            m = Chem.MolFromSmiles(self.smiles[i])
            self._cache[i] = m
        return m

    def clear(self):
        self._cache.clear()

    def gen(self, target):
        m_lo = target / (1 + ERR_HI * 1e-6)
        m_hi = target / (1 + ERR_LO * 1e-6)
        rows = {}
        for ti, (name, fwd, delta, inv) in enumerate(self.tbl):
            dm = L.chem.formula_mass(delta)
            a = int(np.searchsorted(self.mass, m_lo - dm - 0.05, "left"))
            b = int(np.searchsorted(self.mass, m_hi - dm + 0.05, "right"))
            for i in range(a, b):
                pmol = self._mol(i)
                if pmol is None:
                    continue
                try:
                    prods = L.rxn(fwd).RunReactants((pmol,))
                except Exception:
                    continue
                for p in prods:
                    m = p[0]
                    try:
                        Chem.SanitizeMol(m)
                        mass = Descriptors.ExactMolWt(m)
                    except Exception:
                        continue
                    if not (m_lo <= mass <= m_hi):
                        continue
                    Chem.RemoveStereochemistry(m)
                    s = Chem.MolToSmiles(m)
                    r = rows.get(s)
                    if r is None:
                        r = rows[s] = dict(mass=mass, npar=set(), tf=set())
                    r["npar"].add(self.keys[i])
                    r["tf"].add(ti)
        return rows


def fingerprints(smis, bits):
    out = np.zeros((len(smis), len(bits)), np.uint8)
    ok = []
    for i, s in enumerate(smis):
        fp = L.chem.raw_fingerprint(s)
        ok.append(fp is not None)
        if fp is not None:
            out[i] = fp[bits]
    return out, np.array(ok, bool)


def channel(rows, z, bits, drop_keys):
    """Replicates vt_core.score_one selection with prior=0: z-norm, drop pool keys + dup keys, keep K."""
    smis = list(rows)
    F, ok = fingerprints(smis, bits)
    fz = np.full(len(smis), -np.inf)
    fz[ok] = F[ok].astype(np.float32) @ z.astype(np.float32)
    fin = np.isfinite(fz)
    mu = float(fz[fin].mean()) if fin.sum() >= 5 else 0.0
    sd = float(fz[fin].std()) or 1.0
    s = np.where(fin, (fz - mu) / sd, -np.inf)
    keys = [L.score_key(x) for x in smis]
    order = np.argsort(-s, kind="stable")
    seen, kept = set(), []
    for o in order:
        if not np.isfinite(s[o]) or len(kept) >= K_KEEP:
            break
        k = keys[o]
        if k is None or k in seen or k in drop_keys:
            continue
        seen.add(k)
        kept.append(dict(smi=smis[o], key=k, s=float(s[o]), fz=float(fz[o]),
                         npar=len(rows[smis[o]]["npar"])))
    return kept, dict(mu=mu, sd=sd, n_window=len(smis)), s, keys


def truth_report(truth, rows, kept, stats, z, bits, tower_smis, s_all, drop_keys):
    sk = L.score_key(truth)
    Ft, ok = fingerprints([truth], bits)
    fz_t = float(Ft[0].astype(np.float32) @ z.astype(np.float32)) if ok[0] else None
    s_t = (fz_t - stats["mu"]) / stats["sd"] if fz_t is not None else None
    gen = any(L.score_key(x) == sk for x in rows)
    rank = next((j + 1 for j, c in enumerate(kept) if c["key"] == sk), None)
    Ft2, ok2 = fingerprints(tower_smis, bits)
    tfz = np.where(ok2, Ft2.astype(np.float32) @ z.astype(np.float32), np.nan)
    tz = (tfz - stats["mu"]) / stats["sd"]
    tz1 = float(tz[0]) if len(tz) and np.isfinite(tz[0]) else -50.0
    margin = (s_t - tz1) if s_t is not None else None
    have = set(L.score_key(x) for x in tower_smis) - {None}
    new_idx = [j for j, c in enumerate(kept) if c["key"] not in have]
    j_truth = next((n for n, j in enumerate(new_idx) if kept[j]["key"] == sk), None)
    fill_rank = (FILL0 + j_truth) if (j_truth is not None and j_truth < FILLN) else None
    pct = None
    if s_t is not None:
        fin = np.isfinite(s_all)
        if fin.any():
            pct = float((s_all[fin] < s_t).mean())
    return dict(sk=sk, in_dropset=sk in drop_keys, generated=bool(gen), rank_in_channel=rank,
                fz=fz_t, s=s_t, s_pct=pct, tz1=tz1, margin=margin,
                would_rank1=bool(margin is not None and margin > C1),
                n_new_before=j_truth, fill_rank=fill_rank)


def spectra_from_rows(sub):
    out = []
    for r in sub.itertuples():
        ce = r.collision_energy_ev
        ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
        ce_arr = ce_arr[np.isfinite(ce_arr)] if len(ce_arr) else ce_arr
        out.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                        mode=1 if r.ionization_mode == "positive" else -1, adduct=r.adduct,
                        prec=float(r.precursor_mz), ce=float(ce_arr.mean()) if len(ce_arr) else np.nan,
                        ce_n=int(len(ce_arr)) if len(ce_arr) else 1))
    return out[:16]


def spectra_from_test(tp, mid):
    return spectra_from_rows(tp[tp.molecule_id == mid])


def target_of(spectra):
    from casmi import chem as C
    nms = [C.neutral_mass(np.array([s["prec"]]), [s["adduct"]])[0] for s in spectra]
    nms = [x for x in nms if np.isfinite(x)]
    return float(np.median(nms)) if nms else None


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    bank, bits = load_bank()
    pm = L.load_pool()
    POOL = L.build_canon_sets(pm)
    key2smi = {}
    for c, ks in POOL.items():
        for k in ks:
            key2smi.setdefault(k, c)
    pool_keys = set(pm.key.values)
    wg = WindowGen(pm)

    # ---------- (a) calibration
    if mode in ("all", "calib"):
        vl = json.load(open(os.path.join(ROOT, "analysis", "selfcal", "work", "npl05c_live", "vt_lists.json"),
                            encoding="utf-8"))
        tp = pd.read_parquet(os.path.join(ROOT, "data", "test.parquet"))
        calib = {}
        for mid in list(vl)[:3]:
            rec = vl[mid]
            spectra = spectra_from_test(tp, mid)
            tgt = target_of(spectra)
            z = vc.molecule_logits(bank, spectra)
            if z is None or tgt is None:
                continue
            rows = wg.gen(tgt)
            kept, stats, s_all, keys = channel(rows, z, bits, pool_keys)
            tsmis = [key2smi[k] for k in rec["tower_keys"] if k in key2smi]
            Ft, ok = fingerprints(tsmis, bits)
            my_tfz = np.where(ok, Ft.astype(np.float32) @ z.astype(np.float32), np.nan)
            ref = np.array([f for f, k in zip(rec["tower_fz"], rec["tower_keys"]) if k in key2smi])
            m = np.isfinite(my_tfz) & np.isfinite(ref)
            corr = float(np.corrcoef(my_tfz[m], ref[m])[0, 1]) if m.sum() >= 3 else None
            calib[mid] = dict(target_my=tgt, target_ref=rec["target"],
                              n_window_my=stats["n_window"], n_window_ref=rec["n_window"],
                              mu_my=round(stats["mu"], 1), mu_ref=round(rec["fz_mean"], 1),
                              sd_my=round(stats["sd"], 1), sd_ref=round(rec["fz_sd"], 1),
                              tower_corr=corr,
                              tower_mad=float(np.nanmedian(np.abs(my_tfz[m] - ref[m]))) if m.sum() else None)
            print(mid, json.dumps(calib[mid]), flush=True)
            wg.clear()
        json.dump(calib, open(os.path.join(L.OUT, "channel_calib.json"), "w"), indent=1)

    # ---------- (b) panel dbdrop
    if mode in ("all", "panel"):
        panel = pd.read_parquet(os.path.join(PB, "panel.parquet"))
        mc = pd.read_parquet(os.path.join(PB, "main_candidates.parquet"))
        db = mc[mc.scenario == "structure_removed_from_pool"]
        reach = pd.read_csv(os.path.join(L.OUT, "reach_audit.csv"))
        npar_of = dict(zip(reach.mid.str.split(":").str[-1], reach.npar_vt))
        # spectra of the 250 panel molecules from train.parquet
        cols = ["ingest_lib", "inchikey14", "ionization_mode", "adduct", "precursor_mz",
                "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"]
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(os.path.join(ROOT, "data", "train.parquet"))
        parts = []
        for rg in range(pf.metadata.num_row_groups):
            t = pf.read_row_group(rg, columns=cols).to_pandas()
            parts.append(t[t.ingest_lib == "enveda-np-examples"])
        q = pd.concat(parts, ignore_index=True)
        print(f"panel spectra rows: {len(q)} ({time.time()-T0:.0f}s)", flush=True)
        spec_of = {k: g for k, g in q.groupby("inchikey14", sort=False)}

        # population: dbdrop molecules whose truth is in NO candidate list
        truth_in = db.groupby("molecule").is_truth.any()
        cands = db[~db.is_truth].sort_values(["molecule", "rank"])
        hidden = [m for m in truth_in.index if not truth_in[m]]
        # rank by VT reach info: prefer npar>0, error inside window
        rows_out = []
        picked = 0
        for mol in hidden:
            prow = panel[panel.molecule == mol]
            if not len(prow):
                continue
            err = float(prow.mass_error_ppm.iloc[0])
            npar = int(npar_of.get(mol, 0))
            rows_out.append(dict(molecule=mol, ppm_error=err, npar_vt=npar, in_window=(ERR_LO <= err <= ERR_HI)))
        pop = pd.DataFrame(rows_out)
        pop.to_csv(os.path.join(L.OUT, "panel_hidden_population.csv"), index=False)
        sel = pop[(pop.in_window) & (pop.npar_vt > 0)]
        order = sel.sort_values("npar_vt", ascending=False)
        take = list(order.molecule)[:30] if len(order) > 30 else list(order.molecule)
        print(f"dbdrop-hidden: {len(hidden)} mols; in-window+reachable: {len(sel)}; running {len(take)}", flush=True)

        out = []
        bench_all = L.load_bench()
        truth_of = {m["mid"].split(":")[-1]: m["truth_smiles"] for m in bench_all}
        for mol in take:
            try:
                sub = spec_of.get(mol)
                if sub is None:
                    continue
                spectra = spectra_from_rows(sub)
                tgt = target_of(spectra)
                z = vc.molecule_logits(bank, spectra)
                if z is None or tgt is None:
                    continue
                truth = truth_of.get(mol)
                if truth is None:
                    continue
                sk = L.score_key(truth)
                drop = pool_keys - {sk}
                rows = wg.gen(tgt)
                kept, stats, s_all, keys = channel(rows, z, bits, drop)
                tow_keys = list(cands[cands.molecule == mol].candidate_key)[:25]
                tower_smis = [key2smi[k] for k in tow_keys if k in key2smi]
                rep = truth_report(truth, rows, kept, stats, z, bits, tower_smis, s_all, drop)
                rep.update(molecule=mol, n_window=stats["n_window"], n_tower=len(tower_smis),
                           npar_vt=int(npar_of.get(mol, 0)))
                out.append(rep)
                print(f"{mol} gen={rep['generated']} rank={rep['rank_in_channel']} pct={rep['s_pct']} "
                      f"margin={rep['margin']} r1={rep['would_rank1']} fill={rep['fill_rank']} "
                      f"nwin={stats['n_window']} npar={rep['npar_vt']}", flush=True)
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f"ERROR {mol}: {e!r}", flush=True)
            wg.clear()
            json.dump(out, open(os.path.join(L.OUT, "channel_panel.json"), "w"), indent=1)
            if len(out) >= 30:
                break
        json.dump(out, open(os.path.join(L.OUT, "channel_panel.json"), "w"), indent=1)
        if out:
            df = pd.DataFrame(out)
            print("\n== panel dbdrop summary ==")
            print("mols:", len(df), "| generated:", float(df.generated.mean()))
            gen = df[df.generated]
            if len(gen):
                print("of generated: rank<=5:", float((gen.rank_in_channel <= 5).mean()),
                      "| rank<=10:", float((gen.rank_in_channel <= 10).mean()),
                      "| median rank:", gen.rank_in_channel.median())
                print("would_rank1:", float(gen.would_rank1.mean()),
                      "| fill(inserted ranks3-10):", float(gen.fill_rank.notna().mean()))


if __name__ == "__main__":
    main()
