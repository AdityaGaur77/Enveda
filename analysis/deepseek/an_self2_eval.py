"""AN-SELF2 step 3: fit-half gate selection, frozen test-half deltas, paired bootstrap CI.

Reads work/an_self2/ranks.parquet (per-query truth rank for every arm) and reconstructs the
per-edge admission signals only to report how many queries each gate fired on. Nothing here
reads truth to select a gate: truth is used only to score an arm's resulting ranks.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
OUT = W / "an_self2"
sys_path = str(ROOT / "analysis/formulainj/_frozen/cells")
import sys
sys.path.insert(0, sys_path)
from f47 import canonicalize_smiles_to_ik14  # noqa: E402

SHIP = "train|max|allow|t0.00|none0.00"


def mrr(r):
    r = np.asarray(r, float)
    return float(np.mean(np.where((r >= 1) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0)))


def mrr5(r):
    r = np.asarray(r, float)
    return float(np.mean(np.where((r >= 1) & (r <= 5), 1.0 / np.maximum(r, 1), 0.0)))


def topk(r, k):
    return float(np.mean((np.asarray(r, float) >= 1) & (np.asarray(r, float) <= k)))


def boot_paired(a, b, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    idx = rng.integers(0, len(a), (n, len(a)))
    d = (a[idx] - b[idx]).mean(1)
    lo, hi = np.quantile(d, [0.025, 0.975])
    return float(a.mean() - b.mean()), float(lo), float(hi)


def half(k):
    return int(hashlib.md5(str(k).encode()).hexdigest(), 16) % 2 == 0


def edge_table(meta, pairs, dump, cfg):
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    def fp(smi):
        m = Chem.MolFromSmiles(str(smi))
        if m is None:
            return None
        Chem.RemoveStereochemistry(m)
        return gen.GetFingerprint(m)

    st = pd.concat([pd.read_csv(ROOT / f"work/out_v66-sim{k}/sim_truth.csv") for k in range(3)])
    st["mid"] = st.mid.astype(str)
    tsmi = st.drop_duplicates("mid").set_index("mid").smiles.to_dict()
    tm = {k: canonicalize_smiles_to_ik14(str(v)) for k, v in tsmi.items()}
    bmargin = {str(r["key"]): float(meta.loc[str(r["key"]), "base_margin"])
               for r in dump["rows"] if r.get("status") == "ok"}
    top1cos = {str(r["key"]): float(r["top1_cos"]) for r in dump["rows"] if r.get("status") == "ok"}
    r1fp = {k: fp(meta.loc[k, "base_rank1"]) for k in meta.index}

    nbr = {}
    for r in pairs.itertuples(index=False):
        nbr.setdefault(str(r.a), []).append((str(r.b), float(r.cos)))
        nbr.setdefault(str(r.b), []).append((str(r.a), float(r.cos)))
    edges = {}
    for k in meta.index:
        lst = sorted(nbr.get(k, []), key=lambda x: (-x[1], x[0]))[:5]
        lst = [(q, c) for q, c in lst if c >= 0.5]
        out = []
        for q, c in lst:
            lbl = str(meta.loc[q, "base_rank1"])
            agree = (DataStructs.TanimotoSimilarity(r1fp[k], fp(lbl))
                     if r1fp[k] is not None else 0.0)
            out.append(dict(q=q, cos=c, agree=agree, nb_margin=bmargin.get(q, 0.0),
                            nb_top1cos=top1cos.get(q, 0.0),
                            is_t_truth=(canonicalize_smiles_to_ik14(lbl) == tm[k]),
                            label_correct_for_q=(canonicalize_smiles_to_ik14(lbl) == tm[q])))
        edges[k] = out
    return edges


def admitted(edge, c, t_margin):
    if edge["cos"] < c["tau"]:
        return False
    if c["label"] == "strict" and edge["is_t_truth"]:
        return False
    kind, thr = c["gate"], c["thr"]
    if kind == "t_margin" and (t_margin or 0.0) < thr:
        return False
    if kind == "agree" and edge["agree"] < thr:
        return False
    if kind == "nb_margin" and edge["nb_margin"] < thr:
        return False
    if kind == "nb_top1cos" and edge["nb_top1cos"] < thr:
        return False
    return True


def main():
    ranks = pd.read_parquet(OUT / "ranks.parquet")
    info = pd.read_parquet(OUT / "score_info.parquet").set_index("key")
    ranks = ranks.loc[info.index]
    meta = pd.read_parquet(OUT / "meta.parquet").set_index("key")
    pairs = pd.read_parquet(OUT / "pairs.parquet")
    dump = json.loads((W / "an_hedge_b_warm.json").read_text(encoding="utf-8"))
    cfgdf = pd.read_parquet(OUT / "configs.parquet").set_index("id")

    keys = list(ranks.index)
    fit = np.array([half(k) for k in keys])
    ship = ranks[SHIP].values.astype(np.int16)
    edges = edge_table(meta, pairs, dump, cfgdf)
    t_margin = {k: float(meta.loc[k, "base_margin"]) for k in keys}

    cfg = []
    for cid, row in cfgdf.iterrows():
        cfg.append(dict(id=cid, src=row["src"], agg=row["agg"], label=row["label"],
                        tau=float(row["tau"]), gate=row["gate"], thr=float(row["gate_thr"])))

    # per-config fired counts
    fired = {}
    for c in cfg:
        if c["src"] not in ("train+pseudo", "pseudo"):
            fired[c["id"]] = np.zeros(len(keys), int)
            continue
        f = np.array([1 if any(admitted(e, c, t_margin[k]) for e in edges[k]) else 0 for k in keys])
        fired[c["id"]] = f

    # ---------- base table ----------
    rows = []
    for c in cfg:
        v = ranks[c["id"]].values.astype(np.int16)
        sv = np.where((v >= 1) & (v <= 25), 1.0 / np.maximum(v, 1), 0.0)
        ss = np.where((ship >= 1) & (ship <= 25), 1.0 / np.maximum(ship, 1), 0.0)
        rows.append(dict(id=c["id"], src=c["src"], agg=c["agg"], label=c["label"], tau=c["tau"],
                         gate=c["gate"], thr=c["thr"],
                         mrr_fit=mrr(v[fit]), mrr_test=mrr(v[~fit]), mrr_full=mrr(v),
                         mrr5_fit=mrr5(v[fit]), mrr5_test=mrr5(v[~fit]), mrr5_full=mrr5(v),
                         top1_full=topk(v, 1), top5_full=topk(v, 5),
                         fired_fit=int(fired[c["id"]][fit].sum()),
                         fired_test=int(fired[c["id"]][~fit].sum()),
                         fired_full=int(fired[c["id"]].sum()),
                         changed=int((v != ship).sum()),
                         wins=int((sv > ss).sum()), losses=int((sv < ss).sum())))
    T = pd.DataFrame(rows)

    # ---------- fit-half selection among deployable arms ----------
    deploy = T[T.src.isin(["train", "train+pseudo"])].copy()
    gate_rank = {"none": 0, "agree": 1, "nb_margin": 2, "nb_top1cos": 3, "t_margin": 4}
    deploy["grank"] = deploy.gate.map(gate_rank)
    deploy = deploy.sort_values(by=["mrr_fit", "fired_fit", "tau", "grank"],
                                ascending=[False, True, False, True])
    pick = deploy.iloc[0].to_dict()
    pick_id = pick["id"]
    pick_out = {k: (pick[k].item() if hasattr(pick[k], "item") else pick[k])
                for k in ("id", "src", "agg", "label", "tau", "gate", "thr", "mrr_fit",
                          "mrr_test", "mrr_full", "fired_fit", "fired_test", "fired_full",
                          "changed", "wins", "losses")}
    for k in ("agg", "label", "gate", "src", "id"):
        pick_out[k] = str(pick_out[k])

    # ---------- deltas vs shipped on test / full ----------
    def delta_row(cid, mask, label):
        v = ranks[cid].values.astype(np.int16)
        a = [1 / x if 1 <= x <= 25 else 0 for x in v[mask]]
        b = [1 / x if 1 <= x <= 25 else 0 for x in ship[mask]]
        d, lo, hi = boot_paired(a, b)
        wins = sum(1 for x, y in zip(a, b) if x > y)
        losses = sum(1 for x, y in zip(a, b) if x < y)
        return dict(arm=label, id=cid, n=int(mask.sum()), mrr=round(mrr(v[mask]), 5),
                    mrr_ship=round(mrr(ship[mask]), 5), d=round(d, 5),
                    lo=round(lo, 5), hi=round(hi, 5),
                    wins=wins, losses=losses,
                    fired=int(fired[cid][mask].sum()) if cid in fired else 0)

    test_mask = ~fit
    key_arms = [pick_id, "train|sum|allow|t0.00|none0.00",
                "train+pseudo|max|allow|t0.60|none0.00",
                "train+pseudo|sum|allow|t0.60|none0.00",
                "train+pseudo|sum|allow|t0.70|none0.00",
                "train+pseudo|max|strict|t0.60|none0.00",
                "train+oracle|max|allow|t0.60|none0.00",
                "train+oracle|sum|allow|t0.60|none0.00",
                "oracle|max|allow|t0.60|none0.00",
                "pseudo|max|allow|t0.60|none0.00"]
    tab = []
    for cid in dict.fromkeys(key_arms):
        tab.append(delta_row(cid, test_mask, "test"))
        tab.append(delta_row(cid, np.ones(len(keys), bool), "full"))
    D = pd.DataFrame(tab)

    # ---------- best deployable per family, full bench ----------
    fam = {}
    for src, gg in T.groupby("src"):
        b = gg.sort_values("mrr_full", ascending=False).iloc[0]
        fam[src] = dict(id=b["id"], mrr_full=round(float(b.mrr_full), 5),
                        mrr_test=round(float(b.mrr_test), 5), fired_full=int(b.fired_full),
                        changed=int(b.changed), wins=int(b.wins), losses=int(b.losses))

    # ---------- every pseudo/oracle arm vs the same-agg train arm ----------
    same = {}
    for agg in ("max", "sum"):
        base_id = f"train|{agg}|allow|t0.00|none0.00"
        b = ranks[base_id].values.astype(np.int16)
        sub = T[(T["src"].isin(["train+pseudo", "train+oracle"])) & (T["agg"] == agg)]
        dmax = 0
        changed_rows = 0
        for cid in sub.id:
            v = ranks[cid].values.astype(np.int16)
            dd = v != b
            changed_rows += int(dd.sum())
            dmax = max(dmax, int(dd.sum()))
        same[agg] = dict(arms=len(sub), rows_changed_sum=changed_rows,
                         max_rows_changed_one_arm=dmax)

    # ---------- decomposition of shipped promotions ----------
    base_rank = {}
    rk = pd.concat([pd.read_parquet(ROOT / f"work/out_v66-sim{k}/rank_rows.parquet")
                    for k in range(3)], ignore_index=True)
    # recompute with the frozen metric key (the dump's truth_rank is already metric-based)
    dumps = {str(r["key"]): int(r["truth_rank"]) for r in dump["rows"] if r.get("status") == "ok"}
    meta_base = pd.read_parquet(OUT / "meta.parquet").set_index("key")
    for k in keys:
        base = list(meta_base.loc[k, "base_smiles"])
        tm = canonicalize_smiles_to_ik14(str(meta_base.loc[k, "truth_smiles"]))
        r = 0
        for i, s in enumerate(base, 1):
            if canonicalize_smiles_to_ik14(str(s)) == tm:
                r = i
                break
        base_rank[k] = r

    # ---------- label table, fit half ----------
    lab = []
    for k in keys:
        if not half(k):
            continue
        for e in edges[k]:
            lab.append(dict(key=k, q=e["q"], cos=e["cos"], agree=e["agree"],
                            nb_margin=e["nb_margin"], nb_top1cos=e["nb_top1cos"],
                            is_t_truth=e["is_t_truth"], correct_q=e["label_correct_for_q"]))
    L = pd.DataFrame(lab)
    labtab = {}
    for tau in (0.5, 0.6, 0.7):
        s = L[L.cos >= tau]
        if not len(s):
            continue
        labtab[f"tau{tau}"] = dict(n_edges=len(s), n_targets=int(s.key.nunique()),
                                   p_label_is_target=round(float(s.is_t_truth.mean()), 4),
                                   p_label_correct_for_source=round(float(s.correct_q.mean()), 3))
        for lo, hi in ((tau, 0.6), (0.6, 0.7), (0.7, 1.01)):
            b = s[(s.cos >= lo) & (s.cos < hi)]
            if len(b):
                labtab[f"tau{tau}|cos{lo}-{hi}"] = dict(
                    n=len(b), p_label_is_target=round(float(b.is_t_truth.mean()), 4),
                    p_label_correct_for_source=round(float(b.correct_q.mean()), 3))

    out = dict(
        n=len(keys), n_fit=int(fit.sum()), n_test=int((~fit).sum()),
        ship=dict(mrr25=mrr(ship), mrr5=mrr5(ship), top1=topk(ship, 1), top5=topk(ship, 5)),
        base_rank1_exact=int(sum(1 for k in keys if base_rank[k] == 1)),
        truth_in_base=int(sum(1 for k in keys if base_rank[k] > 0)),
        fitted=pick_out,
        deltas=D.to_dict("records"),
        best_by_family=fam,
        pseudo_vs_same_agg=same,
        label_table=labtab,
        table=T.to_dict("records"),
    )
    (OUT / "eval.json").write_text(json.dumps(out, indent=1, default=lambda o: o.item()
                                              if hasattr(o, "item") else str(o)), encoding="utf-8")

    print("n", len(keys), "fit", int(fit.sum()), "test", int((~fit).sum()))
    print("shipped", out["ship"], "base rank1 exact", out["base_rank1_exact"],
          "truth in base", out["truth_in_base"])
    print("\nfitted:", json.dumps({k: pick[k] for k in ("id", "mrr_fit", "mrr_test", "mrr_full",
                                                        "fired_fit", "fired_test", "fired_full")}))
    print("\nkey deltas vs shipped (positive = better):")
    print(D.to_string(index=False))
    print("\nbest by family:")
    for k, v in fam.items():
        print(" ", k, v)
    print("\npseudo/oracle vs same-agg train arm: ", json.dumps(same))
    print("\nlabel table (fit half):")
    for k, v in labtab.items():
        print(" ", k, v)
    print("\nfit-head of deployable arms:")
    print(deploy.head(8)[["id", "mrr_fit", "mrr_test", "fired_fit", "fired_test"]].to_string(index=False))


if __name__ == "__main__":
    main()
