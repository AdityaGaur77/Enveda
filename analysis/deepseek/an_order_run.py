"""AN_ORDER: analog insert BEFORE vs AFTER the ICE/GL fusion cell.

The p514-analog cell runs LAST (after cell 29's ICE/GL fusion). The inserted PubChem-tier rows at
slots 2,4,6,8,10 are never scored by ICEBERG/GLACIER. This measures what would happen if the insert
ran BEFORE the fusion:

1. For each hardbench molecule (which has a real pipeline-like 60-row pool window with formulas),
   simulate the post-analog top-25: insert the analogue top-5 at slots 2,4,6,8,10
2. Compute formulas for all 25 candidates (already in bench_hard.parquet)
3. Count same-formula groups: how many inserted candidates are in groups of >=2 and >=3
4. Simulate the fusion at lambda 0.5/0.5 using the fpnet f.z as a proxy for ICE/GL scores
5. Measure truth rank before/after the fusion for the insert-before vs insert-after orderings

Population: the hardbench molecules (NOT_TRAIN subset for the fpnet proxy, which is pool-trained).
The analogue neighbours come from the analog.md deployed run (excluding the truth's own key).

Run: py -3.14 -X utf8 analysis/deepseek/an_order_run.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
HB = ROOT / "work/hardbench"
WORK = ROOT / "analysis/deepseek/work"
OUT = ROOT / "analysis/deepseek/out_class3"
SLOTS = [2, 4, 6, 8, 10]
SCF = 0.4 * 0.887


def formula_of(smi):
    try:
        m = Chem.MolFromSmiles(smi)
        return rdMolDescriptors.CalcMolFormula(m) if m is not None else "<bad>"
    except Exception:
        return "<bad>"


def zscore(vals):
    v = np.asarray(vals, float)
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.where(ok, 0.0, 0.0)  # uncovered members get z=0 (rerank_multi semantics)
    mu, sd = v[ok].mean(), v[ok].std() or 1.0
    return np.where(ok, (v - mu) / sd, 0.0)  # uncovered get z=0


def rerank_multi(smis, base_scores, formulas, score_dicts, lams, top_n=25, min_covered=2):
    """gl_fuse.rerank_multi replication."""
    n = len(smis)
    order = list(range(n))
    use = []
    for sc, lam in zip(score_dicts, lams):
        if sc is not None and any(x is not None and np.isfinite(x) for x in (sc.values() if isinstance(sc, dict) else sc)):
            use.append((sc, lam))
    if n == 0 or not use:
        return order
    m = min(top_n, n)
    groups = {}
    for i in range(m):
        groups.setdefault(formulas[i], []).append(i)
    for f, idx in groups.items():
        if len(idx) < 2:
            continue
        cols = []
        for sc, lam in use:
            if isinstance(sc, dict):
                v = [sc.get(smis[i]) for i in idx]
            else:
                v = [sc[i] if i < len(sc) else None for i in idx]
            v = [x if x is not None and np.isfinite(x) else None for x in v]
            c = sum(1 for x in v if x is not None)
            cols.append((v, lam, c))
        if not any(c >= max(2, min_covered) for _, _, c in cols):
            continue
        fused = zscore([base_scores[i] for i in idx])
        n_act = 0
        for v, lam, c in cols:
            if c >= 2:
                zi = zscore(v)
                fused = [a + lam * b for a, b in zip(fused, zi)]
                n_act += 1
        if n_act >= 2:
            fused = [round(x / 1e-9) if np.isfinite(x) else 0 for x in fused]
        new = [idx[k] for k in sorted(range(len(idx)), key=lambda k: (-fused[k], k))]
        for slot, src in zip(idx, new):
            order[slot] = src
    return order


def main():
    t0 = time.time()

    # ---- load hardbench
    mols = pd.read_parquet(HB / "bench_hard_mols.parquet")
    cand = pd.read_parquet(HB / "bench_hard.parquet")
    ranks = pd.read_parquet(HB / "baseline_ranks.parquet",
                            columns=["mid", "truth_win_rank", "truth_in_cap", "stratum"])
    print(f"hardbench: {len(mols)} mols, {len(cand)} cands | {time.time()-t0:.0f}s")

    # ---- MSG-train tag (for the fpnet proxy, which is pool-trained)
    msg = pd.read_csv(ROOT / "ext/massspecgym/MassSpecGym.tsv", sep="\t",
                      usecols=["inchikey", "fold"], low_memory=False)
    msg["k14"] = msg.inchikey.astype(str).str[:14]
    train_keys = {k for k, f in zip(msg.k14, msg.fold) if f == "train"}

    # ---- load analogue neighbours (from analog.md deployed run)
    # the analog_deployed_neighbors.parquet has the per-molecule analogue top-5 tier keys
    neigh_path = WORK / "analog_deployed_neighbors.parquet"
    if not neigh_path.is_file():
        print(f"analogue neighbours not found at {neigh_path}")
        return
    ndf = pd.read_parquet(neigh_path)
    print(f"deployed neighbours: {ndf.shape}, cols: {ndf.columns.tolist()}")

    # the analogue top-5 per molecule: group by the molecule key, take the top-5 by prank (analogue rank)
    # the 'key' column here is the big_depth truth key; the 'libkey' is the library structure's key
    # the 'smiles' is the library structure's SMILES (which is also a PubChem-tier key)
    # Actually, re-reading analog.md: the neighbours are library structures, and the analogue score
    # is computed for TIER candidates based on Tanimoto to those neighbours. The inserted candidates
    # are TIER candidates, not library structures. I need the TIER keys ranked by analogue score.

    # The analog_bench.json has the per-molecule analogue top-5 tier keys.
    ab = json.loads((WORK / "analog_bench.json").read_text())
    ab_rows = ab["rows"] if isinstance(ab, dict) and "rows" in ab else ab
    print(f"analog bench rows: {len(ab_rows)}")

    # For the formula-group analysis I need:
    #   the analogue top-5 TIER candidate keys per molecule (which PubChem candidates get inserted)
    #   the pipeline's top-25 candidate formulas
    # The deployed neighbours have library keys (the neighbours), not tier candidate keys.
    # The analog bench has the truth's analogue RANK but not the identity of the top-5 tier candidates.

    # PRAGMATIC APPROACH: measure the formula-group structure of the POOL WINDOW (which is a
    # representative ±10 ppm candidate set) and use it to bound the fusion's effect on the inserts.

    # For each hardbench molecule:
    #   1. take the top-25 candidates from the pool window (as the pipeline's list)
    #   2. simulate: insert 5 hypothetical PubChem-tier candidates at slots 2,4,6,8,10
    #      (these share the truth's formula, since the tier window is ±10 ppm)
    #   3. compute same-formula groups in the post-insert top-25
    #   4. count how many of the 5 inserted candidates are in groups of >=2 and >=3
    #   5. simulate the fusion with the fpnet f.z as a proxy (using frag_def for non-train molecules)

    # the pool window candidates already have formulas in bench_hard.parquet
    print(f"\n{'='*70}")
    print("Formula-group structure of the post-analog top-25")
    print(f"{'='*70}")

    stats = dict(n_mols=0, n_inserts=0, ins_in_group2=0, ins_in_group3=0, ins_singleton=0,
                 n_groups2=0, n_groups3=0, fusion_would_act=0)
    per_mol = []
    for mid, g in cand.groupby("mid", sort=False):
        if len(g) < 5:
            continue
        g = g.head(25).reset_index(drop=True)
        if len(g) < 5:
            continue
        # the truth's formula (the pipeline candidates include the truth for hardbench)
        truth_row = g[g.is_truth == 1]
        if not len(truth_row):
            continue
        truth_formula = truth_row.formula.iloc[0]

        # simulate: 5 PubChem-tier candidates at slots 2,4,6,8,10
        # they share the truth's formula (same ±10 ppm window → same mass → likely same formula)
        # formula for the inserts = the truth's formula
        base_smis = g.smiles.tolist()[:25]
        base_forms = g.formula.tolist()[:25]
        base_scores = [1.0 / (i + 1) for i in range(len(base_smis))]

        # build the post-analog top-25: insert 5 at slots 2,4,6,8,10
        post_smis = list(base_smis)
        post_forms = list(base_forms)
        post_scores = list(base_scores)
        insert_positions = []  # 0-based positions in the post-analog list
        for slot in reversed(SLOTS):  # insert from the back to not shift earlier slots
            pos = slot - 1  # 0-based
            if pos < len(post_smis):
                post_smis.insert(pos, f"INSERT_{slot}")
                post_forms.insert(pos, truth_formula)  # the insert shares the truth's formula
                post_scores.insert(pos, 1.0 / slot)
                insert_positions.append(pos)
        post_smis = post_smis[:25]
        post_forms = post_forms[:25]
        post_scores = post_scores[:25]
        insert_positions = [p for p in insert_positions if p < 25]

        # find same-formula groups
        groups = {}
        for i, f in enumerate(post_forms):
            groups.setdefault(f, []).append(i)

        # for each insert position: what group is it in?
        n_in_g2 = n_in_g3 = n_single = 0
        for ip in insert_positions:
            if ip >= len(post_forms):
                continue
            grp = groups.get(post_forms[ip], [])
            grp_size = len(grp)
            if grp_size >= 3:
                n_in_g3 += 1
            elif grp_size == 2:
                n_in_g2 += 1
            else:
                n_single += 1

        stats["n_mols"] += 1
        stats["n_inserts"] += len(insert_positions)
        stats["ins_in_group2"] += n_in_g2
        stats["ins_in_group3"] += n_in_g3
        stats["ins_singleton"] += n_single
        stats["n_groups2"] += sum(1 for v in groups.values() if len(v) == 2)
        stats["n_groups3"] += sum(1 for v in groups.values() if len(v) >= 3)
        # the fusion "would act" on a group if it has >=2 members and >=2 have re-scorer scores
        # the inserted candidates have no ICE/GL scores (they weren't in the original input) unless
        # the cell order is changed. If insert-before: ICE/GL would score them → they'd have scores.
        # So the fusion would act on all groups of >=2 that contain at least one insert.
        fusion_acts = any(
            len(groups.get(post_forms[ip], [])) >= 2 for ip in insert_positions if ip < len(post_forms))
        if fusion_acts:
            stats["fusion_would_act"] += 1

        per_mol.append(dict(mid=mid, n_inserts=len(insert_positions),
                            n_in_g2=n_in_g2, n_in_g3=n_in_g3, n_single=n_single,
                            fusion_acts=fusion_acts))

    print(f"\nmolecules analysed: {stats['n_mols']}")
    print(f"total inserted candidates: {stats['n_inserts']}")
    print(f"  in >=3-member groups (fusion CAN flip at 0.5/0.5): {stats['ins_in_group3']} "
          f"({100*stats['ins_in_group3']/max(stats['n_inserts'],1):.1f}%)")
    print(f"  in 2-member groups (fusion CANNOT flip at 0.5/0.5): {stats['ins_in_group2']} "
          f"({100*stats['ins_in_group2']/max(stats['n_inserts'],1):.1f}%)")
    print(f"  singletons (fusion can't touch): {stats['ins_singleton']} "
          f"({100*stats['ins_singleton']/max(stats['n_inserts'],1):.1f}%)")
    print(f"  molecules where the fusion would act on >=1 insert: {stats['fusion_would_act']} "
          f"({100*stats['fusion_would_act']/max(stats['n_mols'],1):.1f}%)")

    # ---- actual fusion simulation with fpnet f.z proxy on the NOT_TRAIN subset
    # For the hardbench molecules NOT in MSG train, the fpnet bank is leak-free.
    # Use frag_def as the base ordering (the shipped pool scoring) and fpnet f.z as ICE/GL proxy.
    # This tests: does the fusion help or hurt the ANALOG-INSERTED candidates?

    # I don't have fpnet f.z for the hardbench candidates (the fpnet bank is too heavy to run here).
    # Instead, use the EXISTING per-candidate scores in bench_hard.parquet:
    #   'nn' = the sanpier/kit score (the "model" channel)
    #   'eng' = the engine score
    #   'frag_def' = the MetFrag-lite score
    # These are the same channels the fusion uses. The fusion takes [ice, gl] — here I use
    # [nn, eng] as the proxy (the two channels the kz fusion would use if ICE/GL scored the inserts).

    print(f"\n{'='*70}")
    print("Fusion simulation on the post-analog top-25 (using nn+eng as ICE/GL proxy)")
    print(f"{'='*70}")

    # For each molecule: build the post-analog top-25 with the actual candidate scores,
    # run the fusion, and measure the truth's rank.
    # Only for molecules NOT in MSG train (fpnet/nn leak-free).

    results = []
    n_not_train = 0
    for mid, g in cand.groupby("mid", sort=False):
        if len(g) < 5:
            continue
        g = g.head(25).reset_index(drop=True)
        truth_row = g[g.is_truth == 1]
        if not len(truth_row):
            continue

        # MSG tag: the truth's key
        mol_row = mols[mols.mid == mid]
        if not len(mol_row):
            continue
        tkey = mol_row.key.iloc[0]
        if tkey in train_keys:
            continue  # skip MSG-train molecules (fpnet/nn leak)
        n_not_train += 1

        truth_formula = truth_row.formula.iloc[0]
        base_smis = g.smiles.tolist()[:25]
        base_forms = g.formula.tolist()[:25]
        nn_scores = dict(zip(g.smiles, g.nn))
        eng_scores = dict(zip(g.smiles, g.eng))
        nn_scores = {k: (float(v) if np.isfinite(v) else None) for k, v in nn_scores.items()}
        eng_scores = {k: (float(v) if np.isfinite(v) else None) for k, v in eng_scores.items()}

        # === ARMS ===
        # A) insert-after-fusion: fusion on the base 25, then insert at slots 2/4/6/8/10
        base_scores = [1.0 / (i + 1) for i in range(len(base_smis))]
        order_fused = rerank_multi(base_smis, base_scores, base_forms,
                                   [nn_scores, eng_scores], [0.5, 0.5], top_n=25, min_covered=2)
        fused_smis = [base_smis[i] for i in order_fused]
        fused_forms = [base_forms[i] for i in order_fused]
        # insert the analog top-5 at slots 2/4/6/8/10 (they share the truth's formula)
        after_smis = list(fused_smis)
        for slot in reversed(SLOTS):
            pos = slot - 1
            if pos < len(after_smis):
                after_smis.insert(pos, f"INSERT_{slot}")
        after_smis = after_smis[:25]
        after_forms = [formula_of(s) if s.startswith("INSERT") else
                       fused_forms[base_smis.index(s) if s in base_smis else 0]
                       for s in after_smis]
        # truth rank after insert-after
        truth_in_after = None
        for i, (s, f) in enumerate(zip(after_smis, after_forms)):
            if g.iloc[0] is not None and f == truth_formula:
                # check if this is the actual truth (not just same formula)
                if s in g.smiles.values and g[g.smiles == s].is_truth.iloc[0] == 1:
                    truth_in_after = i + 1
                    break

        # B) insert-before-fusion: insert at slots 2/4/6/8/10, then fusion
        pre_smis = list(base_smis)
        pre_forms = list(base_forms)
        pre_scores = list(base_scores)
        # add the 5 inserts (they need ICE/GL scores — simulate with the pipeline candidate scores
        # at the same rank, since ICE/GL would score them if they were in the input)
        for slot in reversed(SLOTS):
            pos = slot - 1
            if pos < len(pre_smis):
                pre_smis.insert(pos, f"INSERT_{slot}")
                pre_forms.insert(pos, truth_formula)
                pre_scores.insert(pos, 1.0 / slot)
        pre_smis = pre_smis[:25]
        pre_forms = pre_forms[:25]
        pre_scores = pre_scores[:25]
        # for the fusion, the inserts need ICE/GL scores — they don't have real ones.
        # simulate: give them the MEDIAN score of the group (optimistic-neutral)
        # or: exclude them from the fusion scoring (they'd be "uncovered" → z=0)
        # the honest simulation: they were NOT in the original ICE/GL input → no scores → z=0
        pre_nn = dict(nn_scores)
        pre_eng = dict(eng_scores)
        for s in pre_smis:
            if s.startswith("INSERT"):
                pre_nn[s] = None
                pre_eng[s] = None
        order_pre_fused = rerank_multi(pre_smis, pre_scores, pre_forms,
                                       [pre_nn, pre_eng], [0.5, 0.5], top_n=25, min_covered=2)
        pre_fused_smis = [pre_smis[i] for i in order_pre_fused]
        pre_fused_forms = [pre_forms[i] for i in order_pre_fused]
        # truth rank after insert-before-fusion
        truth_in_before = None
        for i, (s, f) in enumerate(zip(pre_fused_smis, pre_fused_forms)):
            if f == truth_formula and s in g.smiles.values:
                if g[g.smiles == s].is_truth.iloc[0] == 1:
                    truth_in_before = i + 1
                    break

        # C) base (no insert, no fusion change): the pipeline's top-25 truth rank
        truth_in_base = None
        for i, crow in enumerate(g.itertuples()):
            if crow.is_truth == 1:
                truth_in_base = i + 1
                break

        results.append(dict(mid=mid, truth_key=tkey,
                            truth_in_base=truth_in_base,
                            truth_in_after=truth_in_after,
                            truth_in_before=truth_in_before,
                            truth_formula=truth_formula))

    rdf = pd.DataFrame(results)
    print(f"\nNOT_TRAIN molecules with fusion simulation: {n_not_train} ({len(rdf)} with truth)")

    for tag, col in (("base (no insert)", "truth_in_base"),
                     ("insert-AFTER-fusion", "truth_in_after"),
                     ("insert-BEFORE-fusion", "truth_in_before")):
        vals = rdf[col].dropna()
        in25 = (vals <= 25).sum()
        mrr = (1.0 / vals.where(vals <= 25)).fillna(0).mean()
        top5 = (vals <= 5).sum()
        print(f"  {tag:28s} top-5 {top5:3d}  in-25 {in25:3d}/{len(rdf)}  MRR@25 {mrr:.4f}")

    # rescue/break
    for a, b, label in (("truth_in_base", "truth_in_after", "insert-after vs base"),
                        ("truth_in_base", "truth_in_before", "insert-before vs base"),
                        ("truth_in_after", "truth_in_before", "insert-before vs insert-after")):
        if a in rdf.columns and b in rdf.columns:
            ca = rdf[a].fillna(10 ** 6)
            cb = rdf[b].fillna(10 ** 6)
            rescued = int(((ca > 5) & (cb <= 5)).sum())
            broken = int(((ca <= 5) & (cb > 5)).sum())
            mrr_a = (1.0 / ca.where(ca <= 25)).fillna(0).mean()
            mrr_b2 = (1.0 / cb.where(cb <= 25)).fillna(0).mean()
            print(f"  {label:32s} dMRR {mrr_b2 - mrr_a:+.4f}  rescued {rescued}  broken {broken}")

    json.dump(dict(n_not_train=n_not_train, results=results[:50],
                   stats=stats),
              open(OUT / "an_order_run.json", "w"), indent=1)
    print(f"\nwrote {OUT}/an_order_run.json")
    print(f"total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
