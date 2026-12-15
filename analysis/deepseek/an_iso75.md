# AN_ISO75 — anatomy of the 75 truths that ship at rank 2–25 with no engine rank-1 rescue

## Defaults rejected

Three approaches written down before the per-molecule audit, and why each is dead here.

1. **Call them isomer ties and add a small Tanimoto/MCS or popularity tiebreak at the top.** Rejected:
   it is a rank-1 gate rule, which is out of scope, and the cheap signals give no usable direction.
   Popularity does point at the truth in 50 of the 61 pairs where both sides have a PubChem value
   (median Δ = −5.04); that is the one signal that does, and the shipped rank still puts the truth
   second, so cashing it means a fusion weight, not a tiebreak. Tanimoto/MCS has no consistent sign:
   `s4496e` has MCS 1.00 (same atoms, different ring closure) while `s53e0e` has MCS 0.40.
   NP-likeness is a wash (median Δ = −0.13).
2. **Add a library/analogue channel or refit the fusion weights.** Rejected twice over: fusion
   weights and library-match/analogue swaps are dead, and these 75 are defined by the truth already
   being inside the shipped 25. The rank-1 impostor *is* what the current library/analogue/fused
   channels chose. More of the same signal cannot move a pair whose only difference is where an –OH
   sits.
3. **Declare a metric artefact: same 14-character InChIKey, so truth and impostor are one compound.**
   Rejected by construction and by measurement. The judge keys are the 14-character skeleton key, so
   a stereo- or isotope-only pair cannot be a rank-1 error at all; 0 of the 75 pairs share a key, and
   0 share an InChI. All 75 differ in constitution, not representation.

Checks on what is used here. (a) Could this be another project? No — every number is the v69-fair
judge, the same 75/58-point residual `an_gold` isolated, and the clean `bench_npc` holdout. (b) Is it
the first thing someone would write? The first thing is "isomers are hard, add a tiebreak"; the
report instead separates five edit classes and shows which one composition-level scoring provably
cannot see. (c) Why this shape: because the deliverable is an anatomy of these 75, the table is one
row per molecule with the descriptor that decides its class, not a scoreboard.

## Verdict

The 75 are not one error, and they are not a metric artefact. 71 of 75 have the truth's exact
molecular formula. Every same-formula pair that has a spectrum in the repo (34/34) explains exactly
the same number of peaks under a subformula annotator, so composition-level evidence is constant
across the pair. 54 of 75 are same-formula constitutional isomers: 32 are positional/attachment or
ring-atom permutations on an unchanged ring-size skeleton (T1), 22 are ring-system changes (T2).
Within T1, 22 of 32 sit on the same Murcko scaffold and 22 of 32 have MCS ≥ 0.90.
The biggest single type is a substituent or ring-atom permutation on an unchanged ring-size skeleton
(32/75, 43 %). The published method built for exactly that situation is fragmentation-tree based
fingerprint prediction with candidate scoring (SIRIUS 4 / CSI:FingerID), which runs offline on CPU
and needs no NIST library.

## What the 75 are

Judge: `work/out_v69-fair{0,1,2}`, the rows with `bucket = C_in_25_not_rank1` and `r2_v != 1`
(truth shipped at 2–25 and the engine-1 rank-1 is not the truth either). That is 75 of 234
molecules and holds 58 points of the 82 % of judged loss that remains after the engine-1 rescue rule
(`an_gold`).

- Ship rank: 18 at 2, 29 at 3, 8 at 4, 7 at 5, 13 at 6–16. Nearly two thirds (47/75, 63 %) are one
  or two places away.
- Formula: 71 identical, 4 different (`s067de`, `s27d6c`, `s75e2e`, `sa2200`).
- Similarity to the rank-1 impostor: median Morgan Tanimoto 0.508, median exact-bond MCS 0.875 of
  the smaller molecule (q10 0.435, q25 0.697), 23 pairs share the same Murcko scaffold.
- Popularity (PubChem prior from `pool_popularity.csv`): the truth has a value in 75/75, the impostor
  in 61/75; where both exist the truth is more popular in 50/61.
- NP-likeness (RDKit `NP_Score`): median Δ = −0.13, not separable.
- Spectra: 38/75 have measured spectra in the repo (the `SIM_SET` rebuild behind
  `work/msgpt/sim*_test.parquet`); the other 37 are hidden-half molecules with no spectrum shipped.
- Peak explanation (subformula match, non-H grid, H solved by mass, 15 ppm, adduct shift table, code
  pattern from `analysis/msgpt/panel_mist.py`): median 64.4 % of peaks explained for truth and 64.4 %
  for impostor. Among the 34 same-formula covered pairs the count is identical in 34/34. The only
  pairs where it moves are formula-different pairs (3 of the 4 that have spectra). A composition-level
  explanation has no discriminating power between same-formula candidates — that is the central
  measuring result of this report.

## The 75, one row each

`MCS` is atoms in the exact-bond MCS, with the fraction of the smaller molecule in brackets.
`rings` is the ring-size multiset, or `same`. `peaks` is truth vs rank-1 impostor, explained/observed
on the spectrum with most peaks. `pop` and `NP` are truth/impostor (`-` = no value). `what differs`
is the audited edit, read from the SMILES pair, not from the descriptor.

| mid | ship | sameF | Tan | MCS | rings | what differs | peaks | pop | NP | type |
|---|---|---|---|---|---|---|---|---|---|---|
| s012ac | 3 | 1 | 0.74 | 32 (0.91) | same | lactone carbonyl moved one atom around the same 6-ring | 241/645 vs 241/645 | 7.1/1.4 | 3.8/3.4 | T1 |
| s012bd | 3 | 1 | 0.69 | 25 (0.96) | same | catechol OH positions swapped inside one ring | 22/31 vs 22/31 | 15.0/2.2 | 1.1/1.2 | T1 |
| s036d8 | 4 | 1 | 0.56 | 28 (0.97) | same | OH moved between steroid ring carbons | - | 18.2/13.1 | 2.8/2.4 | T1 |
| s05020 | 3 | 1 | 1.00 | 37 (0.97) | same | lactone O/C order swapped in the same 5-ring | - | 10.5/6.3 | 1.7/1.7 | T1 |
| s0deab | 3 | 1 | 0.32 | 12 (0.92) | same | OH position on the cyclohexanepentol ring | - | 14.4/3.1 | 2.2/1.6 | T1 |
| s0f1f0 | 2 | 1 | 0.49 | 13 (0.81) | same | N and C order in the saturated ring, same ring sizes | 45/57 vs 45/57 | 10.0/6.6 | 0.4/0.5 | T1 |
| s243e2 | 2 | 1 | 0.29 | 12 (0.92) | same | N-methyl / N-H positions swapped on the purine | - | 18.1/12.1 | -0.8/-0.7 | T1 |
| s37e2a | 3 | 1 | 0.48 | 14 (0.88) | same | furan O position in the tricyclic lactone | 21/38 vs 21/38 | 14.2/12.2 | 1.3/1.0 | T1 |
| s39f3f | 3 | 1 | 0.78 | 21 (0.84) | same | OH positions on the quinic acid ring | 55/343 vs 55/343 | 15.7/7.6 | 2.2/2.0 | T1 |
| s441c5 | 2 | 1 | 0.69 | 32 (0.97) | same | methyl position on the steroid nucleus | - | 15.2/15.5 | 3.2/3.3 | T1 |
| s4496e | 3 | 1 | 0.76 | 42 (1.00) | same | ring O vs C position in the dihydrobenzofuran | 368/484 vs 368/484 | 12.8/8.1 | 1.9/1.9 | T1 |
| s4ae71 | 2 | 1 | 0.65 | 22 (0.96) | same | OH positions on the flavonoid A ring | 162/245 vs 162/245 | 9.4/9.7 | 1.8/1.7 | T1 |
| s4df4e | 2 | 1 | 0.66 | 26 (0.84) | same | ring O/C positions in the polycyclic lactone | - | 10.6/- | 3.1/2.6 | T1 |
| s4f642 | 2 | 1 | 0.47 | 9 (0.82) | same | OH/NH2/COOH positions on the benzene ring | 14/52 vs 14/52 | 12.4/16.1 | 0.4/0.2 | T1 |
| s4fd42 | 3 | 1 | 0.89 | 42 (0.95) | same | OMe position on the indole ring | - | 17.5/4.3 | 0.9/0.9 | T1 |
| s59be3 | 7 | 1 | 0.47 | 38 (0.83) | same | N for C inside the same-size ring, plus H shift | 1151/1213 vs 1151/1213 | 11.4/- | 1.2/1.0 | T1 |
| s5d366 | 10 | 1 | 0.51 | 27 (0.96) | same | OH position on the steroid | 472/619 vs 472/619 | 8.5/14.1 | 3.0/3.3 | T1 |
| s5d9a5 | 4 | 1 | 0.61 | 27 (0.96) | same | OH position on the steroid | - | 17.5/17.2 | 2.4/2.7 | T1 |
| s63480 | 3 | 1 | 0.76 | 21 (0.95) | same | methyl branch position on the C10 chain | - | 11.2/5.8 | 0.1/-0.1 | T1 |
| s69791 | 5 | 1 | 0.70 | 20 (0.95) | same | OMe/OH positions on the flavone | 45/85 vs 45/85 | 7.7/10.6 | 1.1/1.3 | T1 |
| s738da | 3 | 1 | 0.68 | 20 (0.95) | same | OH position on the cinnamoyl phenyl | - | 9.8/2.6 | 0.1/0.1 | T1 |
| sa3d9a | 3 | 1 | 0.44 | 23 (0.96) | same | OH position and one double bond shifted | 51/224 vs 51/224 | 7.1/3.8 | 3.5/3.7 | T1 |
| saa52a | 3 | 1 | 0.75 | 31 (0.97) | same | C-glucosyl position on the flavone | 243/341 vs 243/341 | 11.3/11.5 | 2.0/2.0 | T1 |
| saacca | 3 | 1 | 0.54 | 19 (0.95) | same | OH position on the 13-membered ring | - | 14.3/- | 2.7/3.0 | T1 |
| sb3e11 | 2 | 1 | 0.48 | 13 (1.00) | same | two OH positions on the coumarin | - | 12.3/11.1 | 1.0/1.5 | T1 |
| sc0289 | 5 | 1 | 0.93 | 21 (0.88) | same | glucosyl and OH positions swapped | - | 13.1/6.3 | 2.1/2.1 | T1 |
| sc3b51 | 3 | 1 | 0.73 | 36 (0.82) | same | two OMe positions on the flavone | - | 8.9/2.9 | 1.7/1.7 | T1 |
| sd9f75 | 3 | 1 | 0.63 | 22 (0.85) | same | glucosyl and OMe positions swapped | - | 9.4/2.4 | 2.2/2.0 | T1 |
| se0327 | 3 | 1 | 0.74 | 31 (0.97) | same | OH position on the flavonoid | - | 13.8/6.5 | 1.7/1.9 | T1 |
| se8fd7 | 3 | 1 | 0.60 | 32 (0.97) | same | OH position on the steroid | - | 14.1/5.7 | 2.2/1.9 | T1 |
| seec4b | 2 | 1 | 0.73 | 40 (0.68) | same | biaryl attachment point moved in the vindoline half | - | 17.2/2.8 | 1.5/1.5 | T1 |
| sfd71f | 3 | 1 | 0.62 | 27 (0.96) | same | OH position on the steroid | - | 14.1/9.4 | 3.3/3.2 | T1 |
| s08636 | 2 | 1 | 0.26 | 13 (0.62) | none -> 3 | open chain vs epoxide ring (0 vs 1 ring) | 3/65 vs 3/65 | 7.4/- | 2.1/1.7 | T2 |
| s0b75e | 3 | 1 | 0.23 | 8 (0.42) | 5.5.6 -> 6.6 | indole 5-ring vs amide; ring count 5.5.6 vs 6.6 | 53/236 vs 53/236 | 15.0/7.6 | -0.5/-0.6 | T2 |
| s101a8 | 4 | 1 | 0.19 | 10 (0.71) | 5.6 -> 5 | ring opened: 5.6 vs 5 | 112/306 vs 112/306 | 9.6/2.3 | 3.0/2.8 | T2 |
| s13bde | 2 | 1 | 0.33 | 30 (0.97) | 5.6.6.6 -> 6.6.6.6 | furan vs pyran: 5.6.6.6 vs 6.6.6.6 | - | 4.2/4.7 | 3.0/2.6 | T2 |
| s15522 | 3 | 1 | 0.50 | 32 (0.91) | 5.5.5.6.6.6.6.7 -> 5.5.5.6.6.6.6.6 | 7-ring vs 6-ring | 2450/2726 vs 2450/2726 | 6.2/2.2 | 1.8/1.5 | T2 |
| s1cfb3 | 10 | 1 | 0.67 | 26 (0.74) | 5.6.6.6.6 -> 6.6.6.6.6 | 5-ring vs 6-ring ether | 489/685 vs 489/685 | 9.7/16.4 | 2.3/2.0 | T2 |
| s40d88 | 4 | 1 | 0.10 | 8 (0.44) | 6.6.6 -> 6.6 | ring count/fusion change 6.6.6 vs 6.6 | 268/463 vs 268/463 | 13.0/- | 1.8/-0.1 | T2 |
| s4f3d1 | 2 | 1 | 0.37 | 24 (0.96) | 5.6.6.6.6.7 -> 5.6.6.6.6 | extra 7-ring | - | 11.1/- | 1.5/1.0 | T2 |
| s4f9d1 | 3 | 1 | 0.51 | 25 (0.96) | 5.6.6.6.6 -> 5.6.6.6 | extra ring: 5.6.6.6.6 vs 5.6.6.6 | 343/428 vs 343/428 | 17.5/5.6 | 1.2/1.1 | T2 |
| s53e0e | 2 | 1 | 0.19 | 6 (0.40) | 5.6.6 -> 5.6 | ring opened: 5.6.6 vs 5.6 | - | 9.3/4.3 | 0.1/-1.6 | T2 |
| s602c6 | 3 | 1 | 0.51 | 48 (0.71) | 6.6.6.6.6.6.11.12 -> 6.6.6.6.6.6.12 | macrocycle opened: 11.12 ring vs none | 42/67 vs 42/67 | 10.1/2.4 | 1.5/1.2 | T2 |
| s7a9d3 | 2 | 1 | 0.43 | 12 (0.75) | 5.6 -> 5.5.6 | 5.6 vs 5.5.6 ring system | 57/91 vs 57/91 | 12.3/- | 0.4/-0.8 | T2 |
| s934b5 | 6 | 1 | 0.30 | 22 (0.81) | 5.6.6 -> 6.6 | 5-ring opened: 5.6.6 vs 6.6 | - | 6.8/3.9 | 3.5/2.2 | T2 |
| sb2629 | 5 | 1 | 0.59 | 55 (1.00) | 5.6.6.6.6.6.6.6 -> 6.6.6.6.6.6.6 | 5-ring acetal opened / ring sizes 5.6* vs 6* | - | 12.9/12.9 | 3.0/2.9 | T2 |
| sb2d31 | 2 | 1 | 0.29 | 12 (0.63) | 6.6.6 -> 6.6 | chromanone ring opened to chalcone | 69/95 vs 69/95 | 12.5/7.7 | 1.7/0.7 | T2 |
| sb9c6c | 12 | 1 | 0.26 | 32 (0.91) | 6.6.6.6.6 -> 5.6.6.6.6 | 5- vs 6-ring in the triterpene | 22/185 vs 22/185 | 12.7/- | 3.3/3.1 | T2 |
| sd038c | 4 | 1 | 0.29 | 13 (0.59) | 6.6.6 -> 6.6 | chromanone ring opened to chalcone | 53/72 vs 53/72 | 7.3/5.7 | 1.2/0.8 | T2 |
| sd893d | 3 | 1 | 0.19 | 14 (0.61) | 5.5.5.6.6 -> 5.6.6.6 | ring sizes 5.5.5.6.6 vs 5.6.6.6 | 85/116 vs 85/116 | 15.2/2.4 | 2.2/1.0 | T2 |
| se6a70 | 2 | 1 | 0.42 | 18 (0.95) | 6.6.7 -> 3.6.6.7 | ketone 7-ring vs epoxide 3-ring | 100/384 vs 100/384 | 13.8/11.4 | -0.1/0.2 | T2 |
| sf7c0a | 16 | 1 | 0.59 | 34 (0.97) | 5.6.6.6 -> 5.5.6.6.6 | 5-ring opened, ring sizes 5.6.6.6 vs 5.5.6.6.6 | 78/98 vs 78/98 | 7.4/2.1 | 2.4/2.3 | T2 |
| sf8d1e | 5 | 1 | 0.46 | 33 (0.94) | 5.6.6.14 -> 5.6.6.13 | macrocycle 14 vs 13 and lactone vs amide | 891/1092 vs 891/1092 | 14.4/0.7 | 2.2/2.7 | T2 |
| sffe3c | 12 | 1 | 0.10 | 18 (0.43) | 5.6.6 -> 6.6.6.6 | two rings changed: 5.6.6 vs 6.6.6.6 | - | 12.9/- | 1.7/0.6 | T2 |
| s26722 | 4 | 1 | 0.60 | 33 (0.75) | same | disaccharide identity/attachment (rhamnose vs glucose link) | 32/39 vs 32/39 | 10.1/3.9 | 1.9/2.1 | T3 |
| s2c44e | 7 | 1 | 0.90 | 66 (0.88) | same | sugar chain attachment order changed | - | 11.2/3.0 | 2.1/2.0 | T3 |
| s3f8b9 | 13 | 1 | 0.75 | 32 (0.76) | same | second sugar C- vs O-linked | - | 7.5/10.7 | 1.9/1.9 | T3 |
| s7b2e3 | 3 | 1 | 0.82 | 56 (0.84) | same | sugar count/orders and acid vs ester on the sugar | - | 11.0/- | 1.5/1.6 | T3 |
| s8eb2c | 4 | 1 | 0.77 | 35 (0.76) | same | sugar ester vs glycoside on the triterpene | 182/488 vs 182/488 | 6.4/4.5 | 3.1/3.1 | T3 |
| s970c2 | 4 | 1 | 0.66 | 34 (0.76) | same | galloyl on sugar CH2 vs anomeric O | 51/53 vs 51/53 | 8.9/4.9 | 1.1/1.1 | T3 |
| s9874f | 3 | 1 | 0.70 | 31 (1.00) | 5.6.6.6 -> 6.6.6.6 | 5- vs 6-membered sugar ring | 21/30 vs 21/30 | 10.4/10.1 | 2.2/2.0 | T3 |
| sb9527 | 2 | 1 | 0.73 | 21 (0.66) | same | sugar chain attachment order changed | 5/38 vs 5/38 | 14.5/3.2 | 1.2/1.3 | T3 |
| sd7817 | 5 | 1 | 0.50 | 17 (0.94) | same | ribose vs deoxy-ribose (sugar OH/ring O) | - | 12.3/13.0 | 1.2/1.1 | T3 |
| secf7e | 3 | 1 | 0.90 | 45 (0.80) | same | terminal sugar attachment to the middle sugar | - | 12.7/4.6 | 1.9/1.9 | T3 |
| sf1c84 | 13 | 1 | 0.51 | 23 (1.00) | 5.6 -> 6.6 | furanose vs pyranose sugar | - | 19.1/16.3 | 2.1/1.6 | T3 |
| s5bc61 | 16 | 1 | 0.37 | 18 (0.95) | same | N-oxide vs tertiary amine + OH | - | 12.2/8.3 | 1.6/1.4 | T4 |
| s81acc | 5 | 1 | 0.59 | 27 (0.45) | same | C=N vs C=C bond order in the indolenine half | - | 17.8/- | 1.5/1.5 | T4 |
| se2c74 | 5 | 1 | 0.35 | 15 (0.65) | same | carbamate/ester connectivity and tautomer | - | 14.7/- | -0.4/0.1 | T4 |
| s067de | 2 | 0 | 0.15 | 14 (0.37) | 5.5.6.6.6.6 -> 5.6.6.6.6 | formula C33H30N4O2 vs C28H31N4O4; unrelated scaffolds | 79/220 vs 92/220 | 14.6/- | -1.0/-1.4 | T5 |
| s27d6c | 3 | 0 | 0.07 | 12 (0.43) | 5.5.6.6.6.6 -> 5.6.6 | formula gains F3; unrelated scaffolds | 322/611 vs 365/611 | 15.7/- | -0.2/-1.4 | T5 |
| s45cc1 | 3 | 1 | 0.16 | 11 (0.69) | same | cyclopentane acid vs butenolide; MCS 11/16 | - | 8.8/1.1 | 2.4/2.1 | T5 |
| s676ea | 2 | 1 | 0.18 | 8 (0.40) | same | xanthone vs benzopyrylium fusion, shared MCS 8 atoms | - | 13.8/8.3 | 1.2/1.2 | T5 |
| s75e2e | 7 | 0 | 0.09 | 13 (0.29) | 3.4.5.5.6.6.6.6.6.8 -> 6.6.6.6.6.6.6 | formula C37H44ClNO6 vs C33H39N3O8; unrelated | 79/80 vs 79/80 | 9.8/2.5 | 2.4/-0.1 | T5 |
| s82c1b | 11 | 1 | 0.30 | 9 (0.45) | same | xanthone vs aurone fusion, shared MCS 9 atoms | - | 7.0/4.1 | 1.2/0.8 | T5 |
| sa2200 | 3 | 0 | 0.07 | 4 (0.27) | 5.6 -> none | formula C8H11N5O3 vs C8H15NO4; unrelated | 39/130 vs 25/130 | 16.5/2.3 | -0.5/1.5 | T5 |

## Types

Five classes, assigned by reading each pair; the mechanical descriptor rule and its crosstab to the
audited labels are in `work/iso75_types.csv` and `work/iso75_final.csv`, so the audit is checkable.

| type | what it is | n | share |
|---|---|---|---|
| T1 | positional or ring-atom permutation on an unchanged ring-size skeleton | 32 | 42.7 % |
| T2 | ring system changes: size, count, fusion, opening/closing | 22 | 29.3 % |
| T3 | sugar / glycoside change: count, ring size, attachment point, acyl on sugar | 11 | 14.7 % |
| T4 | bond order / oxidation state on the same skeleton | 3 | 4.0 % |
| T5 | different formula, or same formula but unrelated family | 7 | 9.3 % |

The mechanical rule used for the bench replication (below) gives 43 / 22 / 3 / 7 for
A/B/C/E. Its crosstab against the audit: A → 32 T1, 8 T3, 2 T4, 1 T5. So the rule's blind spot is
sugar *attachment* (same sugar ring count and size) and bond-order edits; it does not mislabel a
single T2. The two taxonomies differ by 11 molecules, which matters when comparing datasets.

T1 detail: 22/32 share the same Murcko scaffold, 22/32 have MCS ≥ 0.90, all 32 share the formula.
Seven are ring-atom permutations rather than substituent moves (lactone O/C order in `s012ac` and
`s05020`, ring N/C in `s0f1f0` and `s59be3`, ring O/C in `s37e2a`, `s4496e`, `s4df4e`); the other
25 are –OH/–OMe/–CH3/glucosyl/N-methyl relocations on a ring. T1 plus T2 is 54/75 (72 %) same-formula
connectivity isomers; T3 adds 11 more sugar-position/identity isomers. The 4 formula-different pairs
and 3 unrelated same-formula pairs are the only candidate-pool/wrong-family errors.

## The biggest type, and the method built for it

T1 is the largest audited type (32/75) and T1+T2 is 54/75. Both are the same evidence problem:
identical precursor ion, identical formula, identical subformula set, identical number of explained
peaks (measured above: 34/34 same-formula pairs), and a difference that exists only in which bonds
are present and where substituents attach. No reweighting of formula, mass, popularity or
composition-level fragment annotation can see that difference.

The published method built for exactly this is fragmentation-tree based molecular fingerprint
prediction with candidate scoring, **SIRIUS 4 + CSI:FingerID** (Dührkop et al.; PNAS 2015 for
CSI:FingerID, Nature Methods 2019 for SIRIUS 4). It predicts a structural fingerprint from the
fragmentation tree of the query spectrum and scores each candidate structure by fingerprint
agreement, which is why it is the standard tool for constitutional isomers of the same formula.
It runs offline: Java, CPU only, its own learned models, MGF input, no NIST library and no GPU.
A few hundred spectra fit comfortably in a Kaggle session; the cost is minutes per spectrum on
4 vCPU, not GPU-days. If the fingerprint model is too heavy to install, **MetFrag**
(Ruttkies et al., J Cheminform 2016) is the lighter offline alternative: it fragments each
candidate in silico and matches the observed peaks directly, also Java, CPU only, no NIST.

What this method would and would not touch here: it can rank within the existing candidate list
(the list already contains the truth for these 75 by definition), so it addresses up to 54/75.
It scores the 22 T2 candidates too, but a ring-opened/closed pair changes ring connectivity, not
just decoration, so the fingerprint has to recover the skeleton and not only the substituent
positions; that is where the 22 will split. It says nothing about the 4 formula-different pairs, and
nothing about truths absent from every candidate list. It is a diagnosis of which published
instrument fits the dominant type, not a proposed rule.

## Replication on the clean bench

`bench_npc` = 1016 MassSpecGym-train-free NP molecules, 655 covered by neural + ftA GLACIER; fused
rank is `z(sc) + z(gl) + z(pop)` exactly as `an_swap_main.py`. Rank-1 errors there: 297 (45.3 % of
655). The bench builder keeps only same-formula rivals (`CalcMolFormula(mm) != form` is dropped), so
the formula axis cannot be measured on it; all 297 errors are same-formula by construction, and the
comparison is to the judge's 71 same-formula pairs.

| type (mechanical rule) | judge, 71 same-formula | bench_npc, 297 errors |
|---|---|---|
| A: same ring-size skeleton, atom composition permuted | 43 (60.6 %) | 143 (48.1 %) |
| B: ring system changes | 22 (31.0 %) | 117 (39.4 %) |
| C: sugar ring count/size changes | 3 (4.2 %) | 17 (5.7 %) |
| E: formula differs or unrelated | 3 (4.2 %) | 20 (6.7 %) |

The two largest types are the same two, in the same order, on both instruments. The A share is
12.5 points higher on the judge (two-proportion z ≈ 1.9, p ≈ 0.05), and the bench's B share is
correspondingly higher. Median exact-bond MCS fraction is 0.727 on the bench versus 0.875 on the
judge, so the judge's rank-1 impostors are the more local edits: the clean bench's errors are
spread over larger structural differences, which is why its ring-system share is higher.

The ordering of the top two is not stable under the audit. The judge's mechanical A is 43, but 8 of
those are sugar attachment, 2 are bond-order edits and 1 is a wrong-family pair, leaving 32 pure
positional. If the bench's A has the same composition (bench A = 143 → ≈ 106 pure positional,
35.7 %), it would sit just below B (39.4 %). What replicates is not "positional is always first";
it is that same-formula connectivity isomers are 90–93 % of rank-1 errors (judge T1–T4 68/75, bench
A–C 277/297), splitting 48–61 % positional/attachment and 31–39 % ring-system, with sugar the next
block. The 4 formula-mismatch pairs in the judge have no bench counterpart to check against, because
the bench cannot produce them.

## Caveats

- Spectra exist for 38/75 only. The hidden half ships no spectra in the repo; the 38 come from the
  `SIM_SET` rebuild of `data/train.parquet`. The peak-explanation column is therefore a half-sample,
  and it is composition-level by construction — its value here is the negative result (identical for
  same-formula pairs), not a per-molecule truth.
- The judge's GLACIER/ICEBERG scores are memorised for 202/234 molecules, so the judge is used only
  to locate the 75 and describe the pairs, never to score a rule. The clean bench is the instrument
  for the type replication.
- Two rows have a stored 14-character key that does not match the InChIKey of the shipped SMILES
  (`s81acc` truth, `sf7c0a` both). Identity bookkeeping on those rows is unreliable; it does not
  change the structural read because the audit used the SMILES pair.
- Type labels are a human audit of 75 pairs, not a classifier. The rule labels and the crosstab are
  shipped so a different reader can disagree with a specific row rather than with the summary.
- The 4 formula-different pairs could be candidate-pool noise rather than a ranking error; the
  `an_gold` bucket does not separate "wrong formula decoy" from "hard isomer".

Data: `analysis/deepseek/work/iso75_pairs.parquet`, `iso75_types.csv`, `iso75_final.csv`,
`iso75_table.md`, `iso75_final_stats.txt`, `bench_npc_types.csv`.
