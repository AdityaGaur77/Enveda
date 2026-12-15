NO-GO
| rule | fires | fix/hurt | units | halves | jitter p95 | verdict |
|---|---:|---:|---:|---:|---:|---|
| r2b 4/4 (reference) | 7 | 4/0 | +2.00 | +1.50 / +0.50 | +1.50 | supports existing base |
| r2d: added 3/4 votes | 2 added; 9 total | 0/0 added | 0.00 added; +2.00 total | 0.00 / 0.00 added | +1.00 | NO-GO: both added fires neutral |
| r2x: all additions over r2b | 17 added; 24 total | 0/0 added | 0.00 added; +2.00 total | 0.00 / 0.00 added | +1.00 | NO-GO: every added fire neutral |
| ISV after r2b | 3 | 0/1 | -0.50 | 0.00 / -0.50 | +0.0125 | NO-GO: one broken leader, no fixes |
| SIB after r2b | 0 | 0/0 | 0.00 | 0.00 / 0.00 | 0.00 | NO-GO: no r5 reach |
| NET after r2b | 0 | 0/0 | 0.00 | 0.00 / 0.00 | 0.00 | NO-GO: no r5 reach |
| PS-T | — | — | — | — | — | UNPRICED: VT runtime inputs absent |

### Defaults rejected

1. Reusing the v69 or r8 neural-vote prices: rejected because the final V9/V10/V11/CP checkpoints trained on v69, and 103/104 r8 molecules are in CV training. Only the 116 r5 keys shared by `r5_clean150.parquet` and `ft/hold_keys.txt` entered the price.
2. Ranking by the same six-scorer fusion used for `fused_margin > 0`: rejected as degenerate. Rank 2 cannot beat rank 1 on that identical margin, so every vote rule is structurally zero. The primary order is instead the independent sanpier stand-in used by `an_rstar_off.py`.
3. Crediting r2d/r2x with r2b's inherited gain: rejected. Their totals are both +2.00, exactly r2b's +2.00; the decision must use the additions, which contribute 0.00.

### Measurement

- Universe: 116 held r5 lists, md5 fit/test = 56/60; 24 non-weak `[M+H]+` and 81 positive-only `[M+H]+` lists. All four neural arrays are complete and finite. The 1000-deep score row replaces the 300-deep row where available. The later `r5_scores_300_extra.pkl` rows are not in the authoritative hold list and were not mixed in.
- Units are summed MRR@25 changes on tautomer-canonical InChIKey14. Halves are `md5(qk) mod 2`, shown as fit/test. Each control has 2,000 draws, samples the same region and fire count without replacement, and preserves the actual challenger-rank mix. The r2d control uses the 24-list non-weak region; r2x uses the 105 covered-proxy lists; ISV uses the 109 lists left after r2b.
- The weak-only part of r2x has 17 eligible lists, so its cap 15 binds. The selected 15 weak fires are all neutral (0.00 units; weak-only jitter p95 0.00). The other two additions are the neutral non-weak 3/4 fires. Caps do not bind for r2b, r2d, or ISV.
- ISV was run through the real `research/r1213/isdb_cell.py` with `work/ds_isdb`: three eligible/fired lists at challenger ranks 4, 3, and 2. `AIKCUENREJQMNO` had the truth at rank 1 and was broken; the other two were neutral. Its p95 preserves the 2/3/4 move mixture.
- SIB and NET were also run on the post-r2b lists. SIB found no eligible sibling pair; NET linked 48/116 molecules but fired none.

### Exactly what is missing / proxied

- `library_max` and `frozen_candidate_evidence.parquet` are absent for r5, so the 0.825 library guard is **open** in every price. These are not guarded production fire counts.
- The shipped post-STRAT lists and the ExtLib/VT snapshots required by `_weak_group` are absent. Sanpier supplies the independent list order, positive-only spectra define the weak proxy, and `[M+H]+` is the coverage proxy.
- Complete ICE/GL scores on the sanpier top 25 are unavailable, so the r2 vote uses the neural-only fused-margin proxy. Cached raw ICE/GL outputs cover the neural top 25, but do not repair the production-list gap.
- PS-T cannot be replayed from the r5 score packs: it needs the VT parent-spectrum state (`PSQ`, `_lib`, `_pk`, `TOWER`), pool-parent spectra/key mapping, and the evidence file. No PS-T number is invented.

Sensitivity: the neural+0.25 popularity order gives r2b 0 fires and r2x only +0.50 added unit, exactly its +0.50 jitter p95 with halves 0.00/+0.50; ISV has one neutral fire. Thus the alternative proxy also fails the beat-control and both-halves tests.

Reproduction: `analysis/deepseek/n1_leakfree_san.py` and `n1_san_addon.py`; raw results in `work/n1_leakfree_san.json`, `work/n1_san_addon.json`, and `work/n1_isv_san_audit.json`. Alternative-order checks are in `work/n1_leakfree.json` and `work/n1_validation.json`.
