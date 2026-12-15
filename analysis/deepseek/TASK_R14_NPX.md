# TASK R14_NPX — the board just proved NPX and E180X help. How far can we push them?
Rules: write only under analysis/deepseek/. Never touch kaggle/ or HANDOFF.md. No push/submit. Never post.
Read SKILL_RULE.txt (antialgorithm) first. Report: analysis/deepseek/r14_npx.md (first line GO or NO-GO). Work all night; save partial results often.

BOARD FACTS (the only judge we trust): p531s = 0.531. Switching OFF NPX -> 0.526. Switching OFF E180X -> 0.526.
So each stage is worth about +0.005 (about 1 rank-1 flip each) on the hidden set. Popularity priors LOST (p524pop 0.460).
Already on the board tomorrow: p531nx = NPX_LEAD_MAX 0.02 -> 0.10 (nothing else changed).

Code (decoded p531s): analysis/outside/p531s_decoded/cell_02.py (config), cell_23_dec0.py (NPX: npx_train trains an
NP-vs-not classifier from train + reference tables; npx_reorder: rank-1 swap only if p(lead)<NPX_LEAD_MAX and lead not
in_table and an alternative within NPX_ALT_DEPTH has in_table and p>NPX_ALT_MIN; then ranks 2-25 by -gamma*ln(rank)+lam*logit p),
cell_25_dec0.py (E180X: demote candidates in synthetic libraries tier A / tier B, excluding COCONUT/LOTUS/NPAtlas).

Steps:
1. Rebuild the NPX classifier locally from the decoded code (data/train.parquet, the reference tables it locates; find them
   under data/ and ext/). Report what "in_table" means exactly.
2. On leak-free benches (analysis/deepseek/work/web1208_v69_*.parquet/.pkl = 234 NP lists; bench_npc; the 18k timsTOF
   clean set, see memory note "clean sim source" in research files / grep r5_clean150, r8_tims) price the rank-1 NPX rule on a grid:
   NPX_LEAD_MAX {0.02,0.05,0.10,0.20,0.30}, NPX_ALT_MIN {0.4,0.5,0.6,0.7}, NPX_ALT_DEPTH {3,5,10}, and whether to drop the
   "not in_table" condition. For each: fires, fixes, breaks, net MRR, 50/50 split CI over 200 seeds, random-jitter control
   (same fire count on random lists, >=100 draws).
   KNOWN ARTIFACT: on v69 truths are always pool members and np-examples are "deliberately common" NPs -> NP rules look
   too good there. Prefer bench_npc / timsTOF clean; report each bench separately.
3. Same for E180X: what would a tier C be (e.g. candidates with no natural-product source AND drug-like)? Price it.
4. Give at most 2 exact one-line probe changes for p531s (cell + old text + new text), ranked, with expected fires on 400.
