IDEA

# Defaults rejected
- "Just dedup by InChIKey14." Default; p524 already has dedup (decompressed cell 14, `ENABLE_K14_DEDUP` ~line 271: `_to_k14` seen-set + backfill). Baseline 400-mol submission (`analysis/deepseek/p524_kaggle_out/baseline_submission.csv`, 688 slots) shows 0 duplicate metric keys.
- "Canonicalize SMILES strings." Wrong target: metric is InChIKey14 after RDKit tautomer canonicalization (`score_key`, `ext/ahmedberatozer__casmi26-v4b-models/code/casmi/chem.py:203-214`), not SMILES text.
- "Strip salts/neutralize/remove isotopes." Measured on 688 real slots: disconnected 0, isotope 0, unparseable 0, score_key!=uncharged key 0, score_key None 0. No measured waste.

# Idea
Add a **final metric-key dedup+compact pass after STRAT** (last mutator) so post-dedup stages cannot emit two slots with the same scoring identity. Use metric `score_key` (tautomer-canonical InChIKey14), not raw InChIKey.

# Evidence (measured)
- Metric: `score_key` = RDKit `TautomerEnumerator().Canonicalize` -> `MolToInchiKey`[:14] (`chem.py:203-214`). Cell 33 support rule uses same (visible ~222-230). Cell 14 dedup uses `_to_k14` (identity_map metric_key first, else RemoveStereochemistry+tautomer key; decomp cell 14 ~189-200) — close but not identical.
- Only dedup pass: cell 14 ~271. `ENABLE_K14_DEDUP/OUTSIDER_FILL` appear as code only inside compressed cell 14.
- Post-dedup mutators with no metric-key uniqueness: cell 33 rewrites submission; cell 38 reranker falls back to raw `Chem.MolToInchiKey(mol)[:14]` (~110); cell 39 AN2 insert uses raw `analog_core.ik14` (`Chem.MolToInchiKey` only, `analysis/deepseek/p524_kaggle_out/analog_src/analog_core.py:187-189`) and asserts only string uniqueness `len(set(out))==len(out)` (cell 39 ~54-64); cell 40 isomer fusion no key/dedup; cell 44 STRAT restores whole pre-late-reranker lists.
- Raw-vs-metric mismatch is real: 9/688 baseline slots (1.3%) raw!=score_key. Analog pool (`work/p524_out/analog_cands.json`, 290 mols, 1307 cands) has 6 mols / 7 metric-duplicate entries where different raw keys collapse to same score_key (e.g. m_53dfe2 keto/enol QLUPSBVPVFFLSX vs DJNFMOJCWBPQQH; m_e1f9f4 SIBDYBZDJHOTIP vs XHEFDIBZLJXQHF). Cell-39 simulation on baseline+analog_cands: 24 chosen, 0 metric dups created (latent risk).
- Observed dups: 0/688 baseline, 0/471 smoke (`work/p524_out/eng_lists.json`).

# Expected board gain
~+0.000 on observed sample (no dups). Insurance only: a wasted slot can cost up to +0.04 MRR for that molecule, but observed probability is low.

# Kill test
On final hidden-run `submission.csv` (after cell 44), count mols where metric-key list has duplicates or a dup sits above a unique candidate. If 0, no gain. Any refill/rerank arm using freed slots must beat random-jitter control (same lambda grid, >=100 draws, fit-selected; jitter baseline ~+0.003, ideas3_dsv4f.md).

# Exact change
`kaggle/p524/casmi26-p524.ipynb` cell 44 (STRAT, "late stages by molecule group"), after restored submission write: add metric-key dedup pass (reuse cell 14 `_to_k14`/score_key logic, decomp ~189-200/271-336), keep first by metric key, refill from pre-STRAT/outsider pool, log `dedup_swaps`. Also align cell 39 key compare (`ac.ik14`, cell 39 ~54-64) to metric key.
