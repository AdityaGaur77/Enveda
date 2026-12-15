NO-GO

# T15_FREE — free-points audit of the p531wcap final lists (116 r5-clean lists)

**Verdict: NO-GO.** On the only measurable wcap-era list population there is nothing to harvest:
0 duplicate metric keys, 0 lists with pad headroom, 0 unparsable SMILES, 0 format defects, and
both fix arms (dedup, dedup+pad) price at exactly 0.000 units under both key conventions. No
cell change is proposed. The one real residual (VT/extlib key exactness) was already found and
priced by audits1130; it is not visible on r5 and is not re-proposed here.

## Defaults rejected

1. **`duplicated()` on the raw smiles string.** The scorer matches the stereo-stripped,
   tautomer-canonical InChIKey-14 (`RemoveStereochemistry` *before* `TautomerEnumerator`), so
   string equality is neither necessary nor sufficient for a wasted slot. Every token was keyed
   with the official f47 canonicalization (ported from `ref_notebooks/metric_now`; an_key.md
   verified that function AST-identical to this repo's f47.py), plus the old tautomer-first key
   and the raw IK14 for comparison.
2. **Auditing the older saved LB outputs in the repo** (p524_kaggle_out, p487_out, nn480-ctrl,
   uniqpost). They are older boards and fast-commit dummies — an_key.md already showed 388/400
   rows there are single-`CCO` placeholders. The wcap-era population is the saved
   `work/n1_runtime` proxy (the same files every T13/T14 r5 price ran on).
3. **Re-running the shipping notebook offline to regenerate the final lists.** The leak-free r5
   bench has no VT/ICE/GL/e160 runtime state (the `n1_leakfree.json` "missing" list), so a
   rebuild would be a new proxy, not the shipped lists. The saved population reproduces 116/116
   from its own pool order, and three of the four checks are order-insensitive anyway.
4. **Proposing a midx479-style dedup+fill cell because a competitor gained +0.014 with it.**
   That gain was on their 0.465 base in October; our Stage 6 has had scorer-exact K14 dedup
   *with* fill since v50 (2026-10-10, then new best 0.434). The audited lists contain 0
   duplicates and 0 pad headroom, so the competitor delta does not transfer.

## Population and scorer

Audited: `work/n1_runtime/submission.csv` = 116 r5-clean lists (`research/r1213/ft/hold_keys.txt`
∩ r5), 2,625 tokens, 2–25 per list (p50 25). This is the standard T13/T14 r5 list population
(`n1_leakfree_san.py`, "N1 primary"): sanpier-order top-25 of each r5 pool, plus the wcap-era
cell-41-style swaps (7 rows) and ISV moves (3 rows). Provenance checks: the base file
`submission_pre_c2probe.csv` reproduces 116/116 from `z(san)` over `r5_scores_300 ∪ 1000` rows;
the moves changed 0 list lengths and 0 multisets (rank-1/2 swaps only). The official scorer
(`ref_notebooks/metric_now/casmi-mean-reciprocal-rank.ipynb`) pins the semantics that make these
checks matter:

- key = `MolFromSmiles → RemoveStereochemistry → TautomerEnumerator.Canonicalize → MolToInchiKey[:14]`,
  RDKit 2026.03.3; first match wins, duplicates after the first gain nothing;
- tokens are split on `;` and stripped; empty tokens are dropped silently; **more than 25
  remaining tokens raises ParticipantVisibleError — the whole submission scores 0**, as do a
  duplicated `molecule_id` and NaN cells; solution rows missing from the submission score 0;
  an unparsable guess never matches (no error).

## Check 1 — duplicate InChIKey14 inside one list: 0 lists

0 lists carry a duplicate official key, a duplicate old-style key, a duplicate raw IK14, or an
exact duplicate string (2,625 tokens). 0 wasted slots; a dedup pass has nothing to remove and
fires 0 lists (priced below). Counterfactual inventory: only 3/116 pools contain any same-query
official-key twin pair at all (3 excess slots pool-wide):

- `FNVAMKDFBTVGOF` and `VGCAJFOJSSFOSL` pools: raws `FNVAMKDFBTVGOF` + `FMWCYHSMXPGOFE` both
  canonicalize to `FMWCYHSMXPGOFE` — in FNVAM's pool one of the pair *is the truth*;
- `GBVCHRDRVDOMQV` pool: `OZTDEQCJNCDWNM` + `TVOOFRCRFXJBRB` → `OZTDEQCJNCDWNM`.

No top-25 drew *both* members of any pair (that is what the 0 duplicate keys means); whether a
single twin member sits in some list was not resolved (the check that named it was lost with the
12-14 reset) — for the duplicate check it is irrelevant, since one member is one scored identity.
The twin risk the midx notebooks monetized is real but tiny here, and the shipped Stage-6
scorer-exact dedup (plus the pool's own raw-key dedup) already stands in front of it.

## Check 2 — lists with fewer than 25 unique IK14: 21 lists, all unpadable

21/116 lists are short, and **all 21 are pool-exhausted** (tokens == pool size): ABFZ 22/22,
BIRIZ 6/6, CHDGJSXGBVKFIF 3/3, DTXKFCMLEVLURZ 19/19, GKSSZFHZBNEQFN 2/2, GVQNVXICGHLXAI 22/22,
IFZBB 5/5, JKBXTXMXBDJJQA 2/2, JPYBMONFRHSCPI 20/20, LNYJHQOHEHEMOO 6/6, MLBROOJXUZKDHY 16/16,
OHHAWMYRUPJTKQ 6/6, OYHPNVXZUBWKJE 13/13, PGFQVSUSZHWQKV 9/9, PLRPWVSWENVYGK 5/5,
PSNOPSMXOBPNNV 15/15, VNOIUJQJSYNRHB 12/12, WLWITBHAANNFHV 15/15, WUXSZVRSSSITPJ 18/18,
XFONTJUFZVROJR 10/10, YSNCVQPXJAIHHN 24/24. **0 lists have a pool candidate left to pad with** —
within-pool padding is impossible by construction, so no pad fix can move anything.

Truth presence in those 21: 18/21 under the bench bookkeeping, 19/21 under the official key. The
only 2 without any truth match (`LNYJHQOHEHEMOO`, `PLRPWVSWENVYGK`) have `truth_in=False` — the
truth is not in the pool at all, so no list edit can recover them; that is candidate generation
(closed territory), not list format. (A third, `IFZBBVYLFVBRSP`, also has `truth_in=False` yet its
truth is matched at rank 1 by a tautomer twin — the check-3 example below.) Note the shipped
pipeline already backfills short lists from outside the pool at ship time (`OUTSIDER_FILL=True`,
20 quad-neural outsiders + 15 ppm LOTUS, Stage 6); the r5 proxy has no outsider state, so it
overstates real shortness.

## Check 3 — unparsable SMILES / IK14 vs candidate-pool IK14

- **Unparsable: 0** of 2,625 tokens under the official canon (and 0 under raw parse). No dead
  slots from parse failures.
- **Old key vs official key: 0 disagreements** on every token and every truth SMILES. The
  stereo-pinned tautomer trap class (where tautomer-first keying diverges from the scorer) has no
  instance in this population — consistent with an_key's 8,558-structure check.
- **Recomputed key vs pool bookkeeping key: 25/2,625 tokens (1.0%, ≥10 lists** — AIKCU×7,
  CLXFLU×4, DTXKF×2, ACRS, BIRIZ, BPPDUZ, IFZBB, LWYNQ, OLWYIR, RCGQAP…) have a recomputed IK14
  different from the pool's precomputed key (precompute-vintage drift; old==f47 on every one).
- **Truth-key bookkeeping: 5/116 queries** (`ACRSCWSDSPDOCV`, `AIKCUENREJQMNO`, `BIRIZXULSMAMOU`,
  `CLXFLUDZZDAVOS`, `FNVAMKDFBTVGOF`) have a recorded `truth_skey` that differs from the key
  recomputed from the truth SMILES. Worked examples: for BIRIZ the bench and the official scorer
  *agree* (rank 6 both — the drift cancels); for **IFZBB the bench books 0 while both SMILES-based
  conventions put the truth at rank 1** (a tautomer twin of the truth leads the list; the truth's
  own raw key is absent from the pool) — the r5 bench understates that list by a full 1.0 unit
  (~+0.0086 MRR over 116). These are bench-hygiene facts, all in the conservative direction for
  pricing; the submission itself contains no defect of this class.

## Check 4 — separator/format issues: 0

0 rows with >25 tokens (the one catastrophic mode: whole-submission zero), 0 empty tokens, no
`;;` / leading / trailing `;`, 0 whitespace variants, 0 non-ASCII characters, 0 commas or quotes
inside tokens (no CSV-quoting edge), header `molecule_id,smiles` CRLF, 116 unique molecule_ids,
0 empty rows. The shipped write path guards this end-to-end: dual-sync (cell 17) asserts 1–25
nonempty tokens without exact duplicates; STRAT (cell 39) asserts 1–25 after snapshot restore;
cell 41 asserts the multiset is unchanged and changed rows have no empty token and no exact
duplicate, falling back byte-identical on any guard; the final proof cell (42) asserts row ids ==
sample ids and ≤25 tokens.

## Pricing (r5, real Stage-6 semantics, both key conventions)

Arms applied to the final 116 lists: **dedup** = remove later official-key duplicates keep-first
(the Stage-6 rule); **dedup+pad** = same, then refill freed/empty slots with the pipeline's own
next-best pool candidates (official-key-unique). Real code, not a proxy of it — this is exactly
what `ENABLE_K14_DEDUP` + `OUTSIDER_FILL` do at Stage 6.

| arm | fires | slots | units (old key) | units (official) | half0/half1 (old) | half0/half1 (official) |
|---|---|---|---|---|---|---|
| dedup | 0 | 0 | 0.000000 | 0.000000 | 0.000 / 0.000 | 0.000 / 0.000 |
| dedup+pad | 0 | 0 | 0.000000 | 0.000000 | 0.000 / 0.000 | 0.000 / 0.000 |

Control (SKILL_RULE): 2,000-draw random-fill control on the same fired slots (same slot counts,
uniform random official-key-unique pool members instead of next-best) = 0.000 mean and p95 under
both conventions (p_ge 1.0). No arm fired, so there is nothing to beat — the fix delta equals the
null exactly. The arms are deterministic structural edits; no score jitter is involved, so the
+0.003 jitter artifact does not apply. Base MRR on this proxy (for scale only; the sanpier order
is a weak stand-in for the shipping order): old key 0.0674 pre / 0.0846 post, official key 0.0774
pre / 0.0904 post.

## The real code's residual (not an r5 measurable, not re-proposed)

The last two writes before cell 41 still key identities with non-scorer-exact functions
(audits1130 findings 1 and 4, both verified still present in this lineage):
Stage 7 `_apex_extlib_overlay._to_k14` (decoded `_a4_up/cell18.py` L168–177) and the VT tier's
channel/tower dedup (`casmi.chem.score_key` — tautomer canonicalize without the stereo strip,
`work/vt_core.py` `score_one` L202) both omit `RemoveStereochemistry`, so on a stereo-pinned
tautomer pair the VT tail can insert a candidate the scorer considers already listed (a dead
slot). audits1130 priced the one-line Stage-7 fix at 0 to +0.004 (most likely 0.000, risk ~none),
and this audit adds: the class has **0 instances among all 2,625 tokens and all pool top-25s
measured on r5** — its only live surface is VT-channel candidates, which the leak-free bench
cannot produce. Carried over from audits1130; not a new proposal.

## What would change the verdict

A real hidden-set `submission.csv` from a p531wcap scoring rerun — the only artifact where the
VT/analog tail exists. If one is ever on disk, rerun `work/t15_audit.py` + `work/t15_audit2.py`
against it; until then every measurable free-point class is empty.

## Reproduction

`py -3.14 -B -X utf8 analysis/deepseek/work/t15_audit.py` and `.../t15_audit2.py` (official f47 +
old + raw keying; MD5 halves; 2,000-draw control; 8-worker pool-twin scan). Ran to completion
12-13/14 before the workspace reset; the reset emptied `work/` (r5 assets, `n1_runtime` csvs and
the two JSON outputs included — `data/` too), so the scripts are kept as the method record and
every number above is quoted from those runs. RDKit 2026.03.3 locally = the scorer's pinned
version, so `f47` here is the scorer key, not an approximation of it.
