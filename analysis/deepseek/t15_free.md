NO-GO — the final wcap lists hold no free points: zero duplicate IK14s, zero parsable-slot waste, and every short list is pool-exhausted, so a dedup/pad fix has nothing to free and cannot move any truth.

| check | lists affected | can dedup/pad move a truth into top 25 or up? | price on r5 | control | verdict |
|---|---:|---|---:|---|---|
| 1. duplicate IK14 inside one list | 0 / 116 | no — no slot is wasted | 0 fires, 0.0000 units, halves 0/0 | 2000-draw random-fill: mean 0, p95 0 | nothing to fix |
| 2. fewer than 25 unique IK14 | 21 / 116 | no — all 21 pools are exhausted (pool == list, wider pool too) | pad fires 0 (nothing to pad with) | same control, 0 | recall problem, not a slot problem |
| 3. unparsable SMILES / IK14 ≠ pool IK14 | 0 unparsable; 25 stale-skey tokens in 15 lists | no — official scorer recomputes keys from SMILES on both sides, tokens score normally | n/a (no list change) | n/a | bookkeeping staleness only |
| 4. separator / format | 0 / 116 | no | n/a | n/a | clean bytes |

### Defaults rejected

1. Auditing the byte-exact hidden-set submission: rejected — it exists only inside the Kaggle commit run. The saved wcap-like proxy (`work/n1_runtime/submission.csv`, 116 r5-clean lists, six-scorer order + real ISV cell output, `n1_leakfree_six.py` → `run_isv`) is the closest saved final-format artifact, and the task allows exactly this.
2. Scoring duplicates by raw SMILES equality or by the bench bookkeeping key alone: rejected — the scorer's own docstring (`ref_notebooks/metric_now/casmi-mean-reciprocal-rank.ipynb`) pins the key to parse → RemoveStereochemistry → TautomerEnumerator → InChIKey14, on both answer and submission. All three conventions were still computed; they agree (0 dups each).
3. Padding short lists from a wider external corpus: rejected here — it is not a "free" fix (new candidate source, the closed P5/LOTUS-backfill family) and the wider r5 pool (`r5_pool_cands2_all`) adds nothing: every short list's wider pool equals its scored pool.
4. Rebuilding the lists from the notebook's nnpop order instead of the saved lists: rejected as the audit population (rebuild matches the saved pre-lists for only 3/116 — the saved lists are six-scorer ordered); the nnpop rebuild was kept only as the offline recall diagnostic.

### What the audit found (116 lists, 2625 tokens)

- **Duplicates (check 1):** 0 lists have two tokens sharing an official IK14 (`f47`), the bench bookkeeping key, or the raw IK14; 0 exact-duplicate tokens. The scored pools themselves have 0 duplicate skeys (`full_scored_key_duplicates: 0` in `t15_pool.json`), so the top-25 draw cannot collide. Counterfactual risk: only 3 lists contain official-key twins anywhere in the pool, at deep positions (120/385, 481/855, 535/734) that never reach the list. The shipped `ENABLE_K14_DEDUP` stage already collected this family of points.
- **Short lists (check 2):** 21 lists carry <25 tokens (min 2, e.g. `GKSSZFHZBNEQFN` 2, `CHDGJSXGBVKFIF` 3, `JKBXTXMXBDJJQA` 2). For all 21, scored pool == wider pool == list length — there is literally nothing left to pad with. 19 of the 21 already contain the truth under the official key (18 under the recorded-skey view; `BIRIZXULSMAMOU` gains a rank-6 hit only under the official key). The 2 real absentees (`LNYJHQOHEHEMOO`, `PLRPWVSWENVYGK`) do not have the truth in their pool at all — unreachable by any slot fix.
- **Parse / key mismatches (check 3):** 0 of 2625 tokens fail RDKit parse (raw and official path; local RDKit is exactly the scorer-pinned 2026.03.3). 25 tokens in 15 lists have a recomputed IK14 that matches no skey in their query's wider pool — the pool rows' recorded skeys are stale (same phenomenon on the truth side: 5 queries where the recorded truth skey ≠ recomputed key of the truth SMILES, e.g. `AIKCUENREJQMNO` → `AOGXYZNUJWXRSK`). 3 of the 25 are truth tokens. Harmless for scoring: the official scorer recomputes both sides from SMILES, so these tokens (and the bench's f47-view MRR 0.0904 vs bookkeeping-view 0.0846, 2 rank differences) are unaffected.
- **Format (check 4):** header `molecule_id,smiles`, CRLF, no quotes, no commas inside tokens, no empty tokens/rows, no leading/trailing/double separators, no whitespace variants, no non-ASCII, no row >25 tokens, all 116 ids distinct.

### Pricing and controls

- Dedup arm and dedup+pad arm (`t15_audit.py`, r5 framework, both key conventions): 0 lists fire, 0.0000 units, md5 halves 0.00/0.00. Random-fill control on the same (empty) fired slots, 2000 draws, seed 1215: mean 0, p95 0, p_ge 1.0. With zero affected lists, replaying the real cell 41 on a no-op diff is tautological, so the framework price is exact, not proxied.
- Offline recall diagnostic (`t15_pool.py`, real wcap cell-41 code exec'd for `_c2_chem`/`_c2_z`): 58/116 truths sit outside the top 25; 13 are not in the pool, 41 of the 45 in-pool absentees have no neural scores at all, and only 4 are scored at ranks 26–639. No available signal (v10/v9/cp/v11/popularity/formula-consensus) ever ranks the truth as the best outsider (`best_outside: 0` everywhere). Best priced rescue: popularity@0.2 at dest 25 → +0.04 units = +0.00034 dMRR, 1 fix in 78 fires, fit-half only, score-jitter p_ge 1.0 and matched-control p_ge 1.0 — noise. The absent-truth problem is recall, not slots.

### Caveats

- Population is the saved r5-clean proxy of the final lists (116 leak-free keys, `research/r1213/ft/hold_keys.txt`), not the hidden-set submission; library_max/ICE-GL snapshots and shipped post-STRAT lists are absent on r5, so the proxy order differs from production. The four audited properties (uniqueness, fill, parse, format) are order-insensitive, which is why the audit transfers.
- Tautomer canonicalization is RDKit-version sensitive; results here use 2026.03.3, the exact scorer pin, so the 5 truth-skey and 25 pool-skey staleness cases are real bookkeeping drift, not local-version artifacts.

Reproduction: `work/t15_audit.py` → `work/t15_audit.json` (checks 1/2/4, parse, fix arms, control), `work/t15_audit2.py` → `work/t15_audit2.json` (key-vs-pool, truth bookkeeping, short-list truth state, csv bytes), `work/t15_pool.py` + `work/t15_pool_cell.py` → `work/t15_pool.json` (real-code recall/rescue pricing with jitter controls), `work/t15_verify.py` / `t15_verify2.py` / `t15_verify3.py` (independent re-verification of all counts on the saved csv).
