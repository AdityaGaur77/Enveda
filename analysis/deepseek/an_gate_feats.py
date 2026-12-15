"""AN_GATE step 1: per-molecule feature table on the v69-fair clean sim (234 np molecules).

Every feature is computable on the real board from pipeline artifacts the notebook already writes
(no truth information): lib_max, ion-mode counts, adducts, instrument, precursor mass, candidate-list
size, formula crowding, engine-1 (FPNet A) top1-top2 score gap, old-ranker gap, GLACIER own gap.

Late rerank measured: fused list (pre) -> shipped list (post) inside c19
  = gl_fuse.rerank_multi z-fusion of GLACIER (GL_LAM 1.5) + ICEBERG (ICE_LAM 1.0) into the fused list,
    slot-preserving, same-formula groups only, min_covered 2  (ICE covered 6 molecules; FRAG_GAP never
    fired; the PubChem merge ran BEFORE the fusion and moves no truth rank).
Outcome: helped = truth rank improved by the rerank, hurt = worsened (metric-aware ranks).
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"


def rr(r):
    r = np.asarray(r, dtype=float)
    return np.where(r > 0, 1.0 / np.where(r > 0, r, 1.0), 0.0)


def build():
    rk = pd.concat([pd.read_parquet(ROOT / f"work/out_v69-fair{k}/rank_rows.parquet").assign(shard=k)
                    for k in (0, 1, 2)], ignore_index=True)
    rk["mid"] = rk.mid.astype(str)
    e1 = pd.concat([pd.read_parquet(ROOT / f"work/out_v69-fair{k}/eng1_rows.parquet") for k in (0, 1, 2)],
                   ignore_index=True)
    e1["mid"] = e1.mid.astype(str)
    ranks = {}
    for k in (0, 1, 2):
        sr = pd.read_csv(ROOT / f"work/out_v69-fair{k}/sim_ranks.csv"); sr["mid"] = sr.mid.astype(str)
        for r in sr.itertuples(index=False):
            ranks[r.mid] = int(r.rank)

    # board-computable query metadata: adduct / instrument / precursor from the test spectra
    sp = pd.concat([pd.read_parquet(ROOT / f"work/msgpt/sim{k}_test.parquet",
                                    columns=["molecule_id", "adduct", "ionization_mode", "instrument_type",
                                             "precursor_mz"]) for k in (0, 1, 2)], ignore_index=True)
    sp["molecule_id"] = sp.molecule_id.astype(str)
    sp["is_mh"] = sp.adduct.astype(str).str.startswith("[M+H]+")
    agg = sp.groupby("molecule_id").agg(has_mh=("is_mh", "max"),
                                        n_spec=("adduct", "size"),
                                        n_mh=("is_mh", "sum"),
                                        inst_dom=("instrument_type", lambda s: s.value_counts().idxmax()),
                                        prec_mz=("precursor_mz", "median"))
    mo = e1.groupby("mid")[["f_n_pos", "f_n_neg", "f_target_mass", "f_lib_max"]].first()

    per = {}
    for mid, g in rk.groupby("mid"):
        pre = g[g.fused_rank <= 25].sort_values("fused_rank")
        post = g[g.final_rank <= 25].sort_values("final_rank")
        tr_rows = g[g.is_truth == 1]
        tr = str(tr_rows.iloc[0].smiles) if len(tr_rows) else None
        r_pre = next((i + 1 for i, s in enumerate([str(x) for x in pre.smiles]) if s == tr), 0)
        r_post = next((i + 1 for i, s in enumerate([str(x) for x in post.smiles]) if s == tr), 0)
        top25 = pre.head(25)
        fcounts = top25.formula.value_counts()
        glv = top25.gl.dropna().values
        # engine-1 (FPNet A) top1-top2 gap from the candidate dump
        ge = e1[e1.mid == mid]
        fz = ge.dropna(subset=["f_fz"]).sort_values("f_fz_rank")
        fz_gap = (float(fz.f_fz.iloc[0]) - float(fz.f_fz.iloc[1])) if len(fz) >= 2 else np.nan
        olds = ge.dropna(subset=["old_score"]).sort_values("old_rank")
        old_gap = (float(olds.old_score.iloc[0]) - float(olds.old_score.iloc[1])) if len(olds) >= 2 else np.nan
        per[mid] = dict(
            lib_max=float(g.lib_max.iloc[0]),
            n_pos=int(mo.loc[mid, "f_n_pos"]), n_neg=int(mo.loc[mid, "f_n_neg"]),
            mass_da=float(mo.loc[mid, "f_target_mass"]) * 1000.0,
            n_cand=len(g),
            top_form_n=int(fcounts.iloc[0]) if len(fcounts) else 0,
            top_form_share=float(fcounts.iloc[0]) / max(len(top25), 1) if len(fcounts) else 0.0,
            n_form_groups=int(fcounts.shape[0]),
            gl_gap=(float(np.sort(glv)[-1] - np.sort(glv)[-2]) if len(glv) >= 2 else np.nan),
            fz_gap=fz_gap, old_gap=old_gap,
            r_pre=r_pre, r_post=r_post, ship_rank=ranks.get(mid, 0),
        )
    df = pd.DataFrame.from_dict(per, orient="index")
    df.index.name = "mid"
    df = df.join(agg).reset_index()
    df["positive_only"] = df.n_neg == 0
    df["has_mh"] = df.has_mh.astype(bool)
    df["is_tims"] = df.inst_dom.astype(str).str.lower().str.startswith("tims")
    df["helped"] = (df.r_post > 0) & ((df.r_pre == 0) | (df.r_post < df.r_pre))
    df["hurt"] = (df.r_pre > 0) & ((df.r_post == 0) | (df.r_post > df.r_pre))
    df["changed"] = df.helped | df.hurt
    df["d_undo"] = rr(df.r_pre) - rr(df.r_post)          # undo-arm per-molecule delta (restore fused list)
    df["d_rerank"] = rr(df.r_post) - rr(df.r_pre)
    df["half"] = ["fit" if int(hashlib.md5(str(m).encode()).hexdigest(), 16) % 2 == 0 else "test"
                  for m in df.mid]
    return df


if __name__ == "__main__":
    df = build()
    W.mkdir(exist_ok=True)
    df.to_csv(W / "an_gate_feats.csv", index=False)
    print("molecules:", len(df), "| fit/test:", df.half.value_counts().to_dict())
    print("helped:", int(df.helped.sum()), "hurt:", int(df.hurt.sum()), "unchanged:", int((~df.changed).sum()))
    print("ship MRR:", round(float(rr(df.ship_rank).mean()), 5),
          "| fused-list MRR:", round(float(rr(df.r_pre).mean()), 5),
          "| rerank dMRR:", round(float(df.d_rerank.mean()), 5))
    print(df[["fz_gap", "old_gap", "gl_gap", "mass_da", "n_cand", "top_form_n", "lib_max"]].describe().loc[["min", "50%", "max"]].to_string())
    print("\nhas_mh:", int(df.has_mh.sum()), "| positive_only:", int(df.positive_only.sum()),
          "| is_tims:", int(df.is_tims.sum()), "| lib_max>=0.825:", int((df.lib_max >= 0.825).sum()))
    print("\nunchanged molecules with no [M+H]+:", int(((~df.changed) & (~df.has_mh)).sum()),
          "of", int((~df.has_mh).sum()), "no-[M+H]+ molecules")
    print("changed among no-[M+H]+:", int((df.changed & ~df.has_mh).sum()))
