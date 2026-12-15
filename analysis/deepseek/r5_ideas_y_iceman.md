NO-GO

Defaults rejected
- "If two adduct spectra pick the same InChIKey14, promote it to rank 1." Generic multi-view consensus; also blocked by this repo's data shape: bench_npc/r1bench scorer outputs are per-molecule (one candidate list per molecule in `work/r1bench/bench_npc.json`), not per-spectrum/per-adduct, so no per-adduct rank-1 exists locally.
- "Average per-adduct scores into one score." Generic ensemble; same blocker, no per-adduct p531 6-scorer dumps in workspace.
- "Trust the [M+H]+ spectrum and ignore others." Generic heuristic; bench_npc bundles spectra but exposes one shared candidate ranking per molecule, so there is nothing to switch between.

What I measured (lens Y: molecules with spectra in 2+ adducts/modes)
- Data: `work/r1bench/bench_npc.json` (1016 mols). 820 have >1 spectrum; 202 have >1 adduct; 116 cross mode (`positive`/`negative`); 0 truth keys appear under multiple mids (`analysis/deepseek/_tmp_inspect5.py`).
- Scorer proxies (local, per-molecule): neural `scores_neural_best_validation_model_npc.json` (col2, key-keyed) and glacier `scores_glacier_stock_bench_npc.json` (SMILES-keyed; 655/1016 exact SMILES overlap, covers 145/202 multi-adduct). `sim` in bench_npc is 1.0 for truth on all rows (identity/oracle field), so not a scorer.
- Neural rank-1 (1016): 143/1016=14.07% overall; 125/814=15.36% single-adduct; 18/202=8.91% multi-adduct; 12/116=10.34% cross-mode. Multi-adduct is harder, but this is a slice property, not a self-consistency action.
- Rank-1 agreement neural==glacier (655 overlap): 74/655=11.3% overall; 62/510=12.2% single-adduct; 12/145=8.3% multi-adduct; 5/75=6.7% cross-mode. When they disagree, glacier is far better: multi-adduct+disagree neural 6/133=4.5% glacier 45/133=33.8% any 38.3% (n=133); single-adduct+disagree neural 28/448=6.3% glacier 136/448=30.4% any 36.6% (n=448).

Idea tested (non-default, Y-conditioned)
Use "multi-adduct/cross-mode" as the activation condition for a disagree-route (blend toward glacier on selected lists), not "disagree everywhere" (the obvious X move). This fits this project because p531 swap already keys on disagreement; the Y question is whether adduct multiplicity adds a consistency alarm.
Arm metric: tie-averaged reciprocal rank proxy on 655 overlap rows, md5 fit/test split, lambda grid {0,0.25,0.5,0.75,1.0}, fit-selected lambda (`_tmp_lensY2.py`).
- base neural MRR 0.268248 (n=655). multi_adduct+disagree n=133: lam=1.0 test 0.302038 vs base_test 0.262945 (delta +0.039092). cross_mode_disagree n=70: delta +0.017247. multi_adduct_all n=145: delta +0.039544.
- Random-jitter control (required): 100 draws, Gaussian sigma=0.01 on RR values, same lambda grid, fit-selected. multi_adduct+disagree mean +0.039132 p90 +0.039524 max +0.039919, real beats 45/100. cross_mode_disagree beats 55/100. multi_adduct_all beats 44/100. None beat the jitter control.
- Also not adduct-specific: single_adduct+disagree shows same glacier-over-neural gap (MRR 0.456 vs 0.211, n=448). The usable signal is disagreement (lens X), not cross-adduct self-consistency.

Verdict
NO-GO for lens Y as a rank-1 move on available artifacts. The literal test (same scorer, same structure across adducts) is unmeasured because per-adduct p531 6-scorer rank outputs are not local. The measurable proxy (adduct-conditioned routing) fails jitter control and collapses to lens X.

To test Y properly: dump per-spectrum rank-1 InChIKey14 (and top-k) for the 202 multi-adduct bench_npc molecules from the 6 p531 scorers, then score same-key agreement per molecule/adduct pair against rank-1 correctness with the same fit-selected jitter control.

Checks (3, for the proxy choice)
- Could fit another project? "No per-view scores, so use metadata gate" is generic; the objects are not (bench_npc adduct/mode fields, r1bench neural/glacier score files, p531 disagree-swap context).
- Most would try first? No; first would be adduct vote/average/best-adduct. I measured the closest feasible proxy and it failed control.
- One sentence why here: 202/116 bench_npc molecules carry multi-adduct/mode evidence but only molecule-level scorer outputs, so adduct consistency cannot move rank 1 until per-adduct scorer dumps exist.