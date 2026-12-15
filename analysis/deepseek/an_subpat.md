# AN_SUBPAT — biosynthetic substitution-pattern prior for position isomers: NO-GO

## Defaults rejected

1. **Motif-presence prior** (catechol/phenol/OMe SMARTS counts, NP-likeness fragments). Dead by
   measurement: in the 71 same-formula pairs, OH and OMe *counts* are equal
   in all 32 T1 pairs; the 12 pairs where a count differs are all T2/T4/T5 (`work/subpat_invariance.py`).
   Position isomers differ in *where*, not *whether* — only a positional ring code can separate them.
2. **Compound-level popularity or scaffold-frequency scoring.** That is `an_popiso` (judge +0.215,
   NO-GO because p524 already consumes popularity) and `an_iso75` (50/61). This prior had to be
   pattern-level with popularity partialled out.
3. **A learned reranker over pattern features.** 32 pairs; the md5-halves machinery would be
   decoration. One frozen rule was the only honest shape, behind the direction gate.

Checks: (a) not portable — corpus, pairs and halves machinery are all this repo's;
(b) the first move (motif presence) is the one measured dead above; (c) a positional code is forced
because 34/34 same-formula pairs explain identical peaks: only connectivity-level evidence
can move them.

## Pattern, frozen before the direction test

Per all-aromatic ring: cyclic sequence of per-position codes H / OH / OM / OG (O-glycoside) /
CO / AL (other C) / F (aromatic fusion) / X, canonical over the dihedral group; counts over
758,956 deduplicated NP structures (LOTUS + COCONUT; the 234 judge truths excluded
by InChIKey14 and canonical SMILES; 434,559 with a ring; 4,467 patterns). Score = mean over rings
of log10(count+1). Top codes are textbook NP chemistry: alkylbenzene 78.9k, fused 39.5k,
phenol+sidechain 31.8k, catechol+sidechain 15.8k, 3-OMe-4-OH+sidechain 11.8k.

## Direction test — the truth side does not win

| population | effective | truth wins |
|---|---|---|
| T1 miss pairs (32) | 13 | **7/13 = 0.538** |
| all same-formula miss (71) | 29 | 14/29 = 0.483 |
| base: truth@1 vs best same-formula 2–5 rival (90) | 41 | 22/41 = 0.537 |

Scope: 10/32 T1 pairs have no aromatic ring (steroids, inositols, macrocycles), 9 tie (edit
outside the aromatic rings), 13 in scope at 54 %. Every effective pair differs in exactly one
ring pattern, with large corpus ratios both ways: truth s012bd catechol 15,812 vs 222,
s738da 31,806 vs 1,684 — but impostor s69791 371 vs 101, s4ae71 190 vs 87, s4f642 151 vs 48. The
impostors were engine-selected from the same NP pool; their patterns are also well attested, so
commonness does not separate truth from impostor. Structure-level counts (log-log r = 0.999) and
raw instead of log counts give identical signs.

## Popularity partialling

Where popularity favours the impostor, the pattern also favours the impostor **7/7** (T1 4/4);
where popularity favours the truth, pattern is 11/19 = 0.579 vs 0.450 in the same base stratum.
Where the pattern speaks at all it echoes popularity, which the board already cashes.

## Verdict

**NO-GO.** 0.538 vs base 0.537 — the preregistered gate ("truth clearly above base rate") is not
met; no frozen rule fitted. Scripts: `work/subpat_corpus.py`, `subpat_dir.py`,
`subpat_invariance.py`, `subpat_robust.py`; outputs `work/subpat_counts.parquet`,
`subpat_miss.csv`, `subpat_base.csv`.
