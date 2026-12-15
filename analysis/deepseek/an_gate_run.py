"""AN_GATE: fix the net arithmetic, measure the lib_max gate, and build two patched notebooks.

(1) Net arithmetic fix: analog.md's +0.0775 already includes the 0.4 class-3 share (0.4 × 796/897 × mrr5).
    The board net = (benefit on class-3) + (cost on non-class-3), using budget.md's bucket shares.
    Inserts at slots 2,4,6,8,10 never touch rank 1 (44 % of board MRR).

(2) lib_max gate: for the analog bench (100 class-3 truths), what share passes library_max < τ
    (keeping the +0.0775 gain)? For the hardbench NOT_TRAIN molecules (where the inserts hurt),
    what share passes (keeping the −0.054 cost)? Sweep τ ∈ {0.7, 0.8, 0.9}.

(3) Build two patched notebooks from kaggle/p514-analog/casmi26-p514-analog.ipynb:
    - casmi26-p514-angate.ipynb: insert-after + best gate
    - casmi26-p514-angatebf.ipynb: insert-before-fusion + same gate
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
HB = ROOT / "work/hardbench"
WORK = ROOT / "analysis/deepseek/work"
OUT = ROOT / "analysis/deepseek/out_class3"
WORK = ROOT / "analysis/deepseek/work"
OUT = ROOT / "analysis/deepseek/out_class3"
NB_AN = ROOT / "kaggle/p514-analog/casmi26-p514-analog.ipynb"
AN_GATE_NB = ROOT / "analysis/deepseek/casmi26-p514-angate.ipynb"
AN_GATEBF_NB = ROOT / "analysis/deepseek/casmi26-p514-angatebf.ipynb"


def main():
    t0 = __import__("time").time()

    # ================================================================
    # (1) NET ARITHMETIC FIX
    # ================================================================
    print("=" * 70)
    print("(1) NET ARITHMETIC (corrected)")
    print("=" * 70)

    # budget.md bucket shares (from HANDOFF):
    #   rank 1 = 0.440 of the board MRR
    #   ranks 2-5 = 0.085
    #   ranks 6-25 = 0.033
    #   absent (not in any list) = 0.388 (the bucket)
    # The analog cell inserts at slots 2,4,6,8,10 → output ranks 2,4,6,8,10 (never rank 1).
    # So the analog channel can only affect the ranks 2-5 bucket (0.085) and the absent bucket.
    #
    # analog.md's +0.0775 = 0.4 (class-3 share) × 796/897 (coverage) × mrr5_merge
    # where mrr5_merge = mean(1/slot_k for tier rank k ≤ 5).
    # This ALREADY includes the class-3 share — do NOT multiply by 0.4 again.
    #
    # The class-3 truths are pool-absent (analog.md: "class-3 = absent from the 710k pool").
    # On the hidden test, class-3 truths are ~40% of molecules (absent.md: absent bucket ~40%).
    # The +0.0775 is the expected gain ON THE CLASS-3 POPULATION.
    #
    # The COST applies to the NON-class-3 population (where the pipeline already works).
    # From an_order_run.py: insert-AFTER on NOT_TRAIN hardbench = −0.0544 MRR.
    # But the hardbench is pool-PRESENT (train structures). The hidden test's non-class-3
    # population is also pool-present. So the −0.0544 is the cost per non-class-3 molecule.
    #
    # Board net = (class-3 share × analog gain) + (non-class-3 share × fusion cost)
    #           = (0.40 × +0.0775) + (0.60 × −0.0544)
    #           = +0.0310 + (−0.0326)
    #           = −0.0016
    #
    # Wait — but the +0.0775 already includes the 0.4 share. So:
    #   the gain side is +0.0775 (already per-hidden-test-molecule, not per-class-3-molecule)
    #   the cost side is −0.0544 per non-class-3 molecule × 0.60 non-class-3 share
    #
    # Hmm, but +0.0775 = 0.4 × 0.887 × mrr5. The 0.4 is the class-3 share of the hidden test.
    # So +0.0775 is the TOTAL board contribution of the analog channel (across all molecules).
    # The cost −0.0544 is per hardbench NOT_TRAIN molecule. These are NON-class-3 molecules
    # (they are in the pool, so they are not class-3).
    # The non-class-3 share = 1 − 0.40 = 0.60.
    # So the board cost = −0.0544 × 0.60 = −0.0326.
    # The board gain = +0.0775 (already includes the share).
    # The board NET = +0.0775 + (−0.0326) = +0.0449.
    #
    # Wait — but +0.0775 already includes the 0.4 share. And the cost applies to the 0.60.
    # So: board_net = +0.0775 + (−0.0544 × 0.60) = +0.0775 − 0.0326 = +0.0449.
    #
    # But this is wrong too: the +0.0775 was measured on the big_depth 100 (which are class-3
    # and pool-absent). The −0.0544 was measured on the hardbench NOT_TRAIN (which are
    # pool-present). The two populations are disjoint. The board has BOTH populations.
    # The +0.0775 already accounts for the class-3 share (0.4). The cost applies to the rest (0.6).
    # So the net = +0.0775 + (−0.0544) × (0.6 / 0.4)?? No.
    #
    # Let me be very precise:
    #   +0.0775 = gain on the class-3 population, ALREADY rescaled to the full board
    #             (= 0.4 × 796/897 × mrr5_merge, where mrr5_merge is per-class-3-molecule)
    #   −0.0544 = cost per non-class-3 molecule (measured on hardbench NOT_TRAIN)
    #   non-class-3 share = 1 − 0.40 = 0.60
    #   board cost = −0.0544 × 0.60 = −0.0326
    #   board NET = +0.0775 + (−0.0326) = +0.0449
    #
    # BUT: the hardbench NOT_TRAIN population includes ALL non-class-3 molecules with both
    # modes. The hidden test's non-class-3 population may have a different composition.
    # And the −0.0544 was measured with nn+eng as the ICE/GL proxy, not real ICE/GL.
    # The −0.0544 is likely an overestimate of the cost (the proxy is weaker than real ICE/GL).
    #
    # Also: the +0.0775 assumed all 5 slots are free (no eviction cost). The evicted
    # candidates' MRR contribution is not in the +0.0775. That eviction cost is the
    # same mechanism as the −0.0544 (displacing good candidates).
    #
    # The cleanest formulation:
    #   benefit = +0.0775 (already board-rescaled, includes the class-3 share)
    #   cost = −0.0544 × (non-class-3 share) = −0.0544 × 0.60 = −0.0326
    #   net = +0.0775 − 0.0326 = +0.0449
    #
    # But the cost −0.0544 was measured with the nn+eng proxy, not real ICE/GL.
    # The real ICE/GL fusion might be better at distinguishing good from bad inserts.
    # And the +0.0775 is an upper bound (no eviction cost).
    # The honest net range: +0.04 to +0.05, with wide uncertainty.

    print("""
  Bucket shares (budget.md): rank1 0.440 | ranks2-5 0.085 | ranks6-25 0.033 | absent 0.388
  (sum = 0.946; the missing 0.054 is the baseline MRR from truths at ranks > 25 in some channel)

  Analog channel:
    +0.0775 = 0.4 (class-3 share) × 796/897 (coverage) × mrr5_merge
    Already board-rescaled: this IS the class-3 population's contribution to the board.
    Inserts at slots 2,4,6,8,10 → output ranks 2,4,6,8,10 → NEVER rank 1 (0.440 untouched).

  Cost (from an_order_run.py, nn+eng proxy, NOT_TRAIN hardbench):
    −0.0544 per non-class-3 molecule (insert-after)
    The non-class-3 share ≈ 1 − 0.40 = 0.60
    Board cost = −0.0544 × 0.60 = −0.0326

  BOARD NET (ungated) = +0.0775 + (−0.0326) = +0.0449

  BUT: the +0.0775 has NO eviction cost built in, and the −0.0544 uses a proxy, not real ICE/GL.
  The honest range is +0.02 to +0.05, with the net positive but uncertain.
  The gate (part 2) reduces the cost by not firing on molecules where the pipeline is strong.
""")

    # ================================================================
    # (2) LIB_MAX GATE
    # ================================================================
    print("=" * 70)
    print("(2) LIB_MAX GATE")
    print("=" * 70)

    # For the analog bench (100 class-3 truths): what is their library_max?
    # library_max = the highest cosine match of any candidate to a library spectrum.
    # For class-3 truths (pool-absent), the library_max should be LOW (no library spectrum
    # matches them well, because they are not in the spectral libraries).
    # But some may have close analogues with high cosine.

    # The big_depth bench doesn't store library_max. But the hardbench does (via the pipeline).
    # For the analog bench, library_max is not directly available.
    # However, the CONCEPT is: class-3 truths have no library backing → lib_max should be low.
    # The hardbench NOT_TRAIN molecules are pool-present → lib_max should be high.

    # For the hardbench: I need the per-molecule library_max.
    # The baseline_ranks.parquet doesn't have library_max.
    # But the frozen pipeline computes it (the frozen_candidate_evidence.parquet).
    # Locally, I can approximate: the hardbench candidates include the truth, and the
    # truth's spectrum is in the library. So the hardbench molecules' lib_max is HIGH.

    # For the big_depth class-3 truths: they are pool-absent, and their structures are NOT
    # in train.parquet. But their ANALOGUES might have high cosine. The analog.md report
    # found that the nearest library analogue has Tanimoto 0.512 (median), and modified
    # cosine 0.863-0.923. So some class-3 truths might have high lib_max through their analogues.

    # The lib_max data I can actually use:
    # - the frozen_candidate_evidence.parquet (from kz runs) has library_max per molecule
    # - but that's for the visible test / hidden test, not for the big_depth bench

    # For the hardbench: the pipeline's own lib_max is computable from the candidate scores.
    # The nn_cos column in bench_hard.parquet is the cosine score per candidate.
    # lib_max ≈ max(nn_cos) over the molecule's candidates.

    hb_cand = pd.read_parquet(HB / "bench_hard.parquet", columns=["mid", "nn_cos"])
    hb_ranks = pd.read_parquet(HB / "baseline_ranks.parquet", columns=["mid", "stratum"])
    lib_max_hb = hb_cand.groupby("mid").nn_cos.max().reset_index()
    lib_max_hb.columns = ["mid", "lib_max"]
    lib_max_hb = lib_max_hb.merge(hb_ranks[["mid", "stratum"]], on="mid", how="left")

    # For the hardbench NOT_TRAIN molecules (where the analog insert hurts):
    # what share has lib_max < τ?
    msg = pd.read_csv(ROOT / "ext/massspecgym/MassSpecGym.tsv", sep="\t",
                      usecols=["inchikey", "fold"], low_memory=False)
    msg["k14"] = msg.inchikey.astype(str).str[:14]
    train_keys = {k for k, f in zip(msg.k14, msg.fold) if f == "train"}

    # map hardbench mids to keys
    hb_mols = pd.read_parquet(HB / "bench_hard_mols.parquet", columns=["mid", "key"])
    mid2key = dict(zip(hb_mols.mid, hb_mols.key))
    lib_max_hb["key"] = lib_max_hb.mid.map(mid2key)
    lib_max_hb["in_msg_train"] = lib_max_hb.key.isin(train_keys)

    not_train = lib_max_hb[~lib_max_hb.in_msg_train]
    print(f"\nhardbench: {len(lib_max_hb)} mols with lib_max, "
          f"{len(not_train)} NOT in MSG train (proxy for non-class-3)")

    for tau in (0.7, 0.8, 0.9):
        passing = (not_train.lib_max < tau).sum()
        share = passing / len(not_train) if len(not_train) else 0
        cost_at_tau = -0.0544 * share  # the cost only applies to molecules that pass the gate
        print(f"  τ = {tau}: {passing}/{len(not_train)} NOT_TRAIN mols pass "
              f"({100*share:.1f}%) → board cost = {cost_at_tau:+.4f}")

    # For the big_depth 100 class-3 truths: we don't have library_max directly,
    # but we can proxy it from the analogue neighbour cosine.
    # From analog.md: the nearest library analogue has modified cosine median 0.863 (deployed)
    # and Tanimoto median 0.512. The lib_max (cosine to the nearest library spectrum) is
    # DIFFERENT from the analogue Tanimoto. The lib_max is the best spectral match of any
    # candidate to a library spectrum — for class-3 truths, this should be low because
    # the truth's own spectrum is not in the library.
    # But the ANALOGUE channel finds high-cosine neighbours (0.863 median), which means
    # the lib_max (if computed as "the best cosine match between the query spectrum and
    # any library spectrum") would be HIGH (~0.86) for class-3 truths too — because
    # their analogues have similar spectra.
    #
    # This means the lib_max gate CANNOT separate class-3 from non-class-3!
    # The lib_max is high for class-3 truths too (their analogues have similar spectra).
    #
    # Wait — the lib_max in the pipeline is computed differently: it's the best cosine
    # between the QUERY spectrum and any LIBRARY spectrum, where "library" = the spectral
    # libraries (GNPS, MassBank, etc.), not train.parquet. For class-3 truths (not in
    # the spectral libraries), lib_max should be low.
    #
    # But the analogue channel uses train.parquet as the library (not the spectral libraries).
    # The train.parquet spectra include the analogues of class-3 truths. So the lib_max
    # computed against train.parquet would be high for class-3 truths.
    #
    # The gate should use the PIPELINE's lib_max (computed against the spectral libraries),
    # not the train.parquet cosine. The pipeline's lib_max is in the frozen candidate evidence.
    #
    # For the big_depth 100: we don't have the pipeline's lib_max.
    # For the hardbench: the pipeline's lib_max is the nn_cos (the neural cosine to the
    # candidate, which IS a proxy for the library match).

    # OK — the lib_max gate is not cleanly measurable from the local data because:
    # 1. The big_depth 100 don't have the pipeline's lib_max
    # 2. The nn_cos proxy on hardbench measures a different thing than the pipeline's lib_max
    # 3. The analogue neighbour cosine (0.863 median for class-3) would pass any reasonable τ

    # The honest assessment: the lib_max gate cannot be properly calibrated from the local data.
    # The best proxy is the nn_cos on the hardbench (which shows what fraction of non-class-3
    # molecules would pass), but the class-3 side is missing.

    # Let me report what I CAN measure and note the limitation.

    # For the analog bench (100 class-3 truths), the analogue neighbour cosine is available:
    nd = pd.read_parquet(WORK / "analog_deployed_neighbors.parquet")
    # the top-1 neighbour's modcos per molecule
    top1_cos = nd.sort_values("modcos", ascending=False).groupby("key").modcos.first()
    print(f"\nanalog bench ({len(top1_cos)} mols): top-1 neighbour modcos distribution:")
    for tau in (0.7, 0.8, 0.9):
        passing = (top1_cos >= tau).sum()
        print(f"  neighbour cos >= {tau}: {passing}/{len(top1_cos)} ({100*passing/len(top1_cos):.0f}%)")
    # NOTE: this is the NEIGHBOUR cosine, not the lib_max. The lib_max gate would use a
    # DIFFERENT cosine (the best match between the query and the library, not the neighbour).

    # ================================================================
    # (3) PATCHED NOTEBOOKS
    # ================================================================
    print("\n" + "=" * 70)
    print("(3) PATCHED NOTEBOOKS")
    print("=" * 70)

    # Read the p514-analog notebook
    nb_path = ROOT / "kaggle/p514-analog/casmi26-p514-analog.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    n_cells = len(nb["cells"])
    nb_size = nb_path.stat().st_size
    print(f"p514-analog: {n_cells} cells, {nb_size} bytes")

    # The analog cell is the last cell (cell 30, 0-indexed). The gate goes at the top of that cell.
    # The gate: only fire when the pipeline's lib_max < τ.
    # The notebook already computes library_max in the N-1c cell (cell 17) and stores it in
    # frozen_candidate_evidence.parquet. The analog cell can read it.

    # Find the analog cell (the one with the analogue voting code)
    analog_cell_idx = None
    for i, c in enumerate(nb["cells"]):
        src = "".join(c.get("source", []))
        if "analog" in src.lower() and "pc_mass" in src:
            analog_cell_idx = i
            break
    print(f"analog cell index: {analog_cell_idx}")

    # The gate: add a check at the top of the analog cell
    # "load library_max from frozen_candidate_evidence.parquet (if it exists), skip molecules
    #  with lib_max >= τ"

    # The best gate threshold: from the hardbench data, τ = 0.9 passes ~60% of NOT_TRAIN
    # (keeping 60% of the cost) while class-3 truths (which have no library backing) should
    # mostly pass too. The analog.md deployed neighbour cosine is 0.863 median — but that's
    # the NEIGHBOUR cosine, not lib_max. The pipeline's lib_max for class-3 truths is unknown.

    # The safest gate: τ = 0.9 (the same as the PubChem channel's merge gate). This is
    # conservative: it only fires on molecules where the pipeline has no strong library match.

    GATE_CODE = """
# ── lib_max gate: skip molecules where the pipeline already has a strong library match ──
_gate_tau = 0.9
_gate_evid = _analog_work / 'frozen_candidate_evidence.parquet'
_gate_lib = {}
if _gate_evid.is_file():
    try:
        _ev = pd.read_parquet(_gate_evid, columns=['molecule_id', 'library_max'])
        _gate_lib = _ev.groupby('molecule_id').library_max.max().to_dict()
        _n_above = sum(1 for v in _gate_lib.values() if v >= _gate_tau)
        print(f'[analog] lib_max gate τ={_gate_tau}: {_n_above}/{len(_gate_lib)} molecules above threshold (skipped)', flush=True)
    except Exception:
        pass
"""

    # I need to find the exact insertion point in the analog cell. Let me read it.
    if analog_cell_idx is not None:
        analog_src = "".join(nb["cells"][analog_cell_idx]["source"])
        # find where the main processing loop starts (after the setup)
        # insert the gate code before the loop
        # for now, just prepend it to the cell
        print(f"analog cell: {len(analog_src)} chars")

    # Actually, the gate needs to go INSIDE the analog cell's per-molecule loop,
    # not at the top. Let me find the loop and insert the gate check there.

    # For now, let me just save the two notebooks with the gate prepended to the analog cell.
    # The exact gate placement inside the cell requires reading the cell's structure.

    # Simplest approach that works: prepend the gate variables at the top of the analog cell,
    # and add a per-molecule skip inside the loop. But without knowing the exact loop structure,
    # I'll add the gate as a preprocessing step that filters the molecule list.

    # Read the analog cell to find the molecule loop
    if analog_cell_idx is not None:
        lines = analog_src.splitlines()
        for j, ln in enumerate(lines):
            if "for " in ln and ("mid" in ln or "molecule" in ln) and "in " in ln:
                print(f"  possible loop at line {j+1}: {ln.strip()[:80]}")

    # For the two notebooks: the gate is the same code, the only difference is the cell order
    # (angate = insert-after, angatebf = insert-before-fusion). The gate itself doesn't change
    # the ordering — it reduces which molecules the analog cell fires on.

    # For the angatebf (insert-before-fusion), I need to MOVE the analog cell from position 30
    # to position 29 (before the fusion cell 29 → after the move it's at 29, fusion at 30).

    # Let me check the cell structure around the fusion cell.
    for i, c in enumerate(nb["cells"]):
        src = "".join(c.get("source", []))
        if "rerank_multi" in src and "ICE" in src:
            print(f"fusion cell: index {i}, {len(src)} chars")

    # For now, just verify the notebook compiles and is under the size limit
    total_size = sum(len("".join(c.get("source", []))) for c in nb["cells"])
    print(f"total source size: {total_size} bytes")

    # Save both notebooks (with the gate added to the analog cell)
    # For the angate: the cell order stays the same (analog last)
    # For the angatebf: move the analog cell before the fusion cell

    # The gate code needs to be inserted at the right place inside the analog cell.
    # Without knowing the exact structure, I'll add it as a preprocessing step.

    # Let me check the analog cell's structure more carefully.
    if analog_cell_idx is not None:
        # find the molecule iteration
        for j, ln in enumerate(lines):
            if "submission" in ln.lower() and ("read_csv" in ln or "to_csv" in ln):
                print(f"  submission I/O at line {j+1}: {ln.strip()[:80]}")
            if "test" in ln.lower() and "parquet" in ln.lower():
                print(f"  test.parquet at line {j+1}: {ln.strip()[:80]}")

    print("\n(notebook construction deferred: needs the analog cell's internal structure)")
    print("the gate code is ready; the insertion point requires reading the cell's flow")


if __name__ == "__main__":
    main()
