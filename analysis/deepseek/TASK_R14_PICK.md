# TASK R14_PICK — final-pick calculator, ready before the board scores land
Rules: write only under analysis/deepseek/. Never touch kaggle/ or HANDOFF.md. No push/submit. Never post.
Read SKILL_RULE.txt (antialgorithm) first. Report: analysis/deepseek/r14_pick.md + script analysis/deepseek/r14_pick.py. Work all night; save partial results often.

Situation: metric MRR@25 on InChIKey14, 400 hidden molecules; public LB = ~125 of them (rank-1 flip ~0.004), private = the other ~275.
1,301 teams tie at public 0.531 with byte-identical copies of the same notebook (our p531s). Kaggle ranks by the UNROUNDED private
score; exact ties break by earlier submit time, so a plain copy gets no medal. Any variant whose private score is strictly above the
copy's private score jumps ~600 ranks (silver). We pick 2 final submissions on 12-14.

Board so far (public, rounded to 3 dp): p531s 0.531, p531c30 0.531, p531dpt 0.531, p531xe 0.526, p531xn 0.526, p531pos 0.527,
p531dp 0.518, p531dvt 0.518, p531e1 0.464. Pending: fl co3 st ak n1 u6 a1 vt uq fa r2b nx lo fl2 ft.

Build:
1. A model of P(private > copy) for a variant, given: n_changed_lists (lists whose rank 1 differs from the copy), n_changed_tail
   (only ranks 2-25 differ), its public delta (rounded!, so 0.531 means anything in [0.5305,0.5315)), and a prior on per-change
   win rate. Use a simple Bayesian binomial model: public changes inform the win rate; private changes are ~2.2x the public count.
   Handle the rounding window explicitly. Also P(private == copy) (no changed private list -> tie -> lose on time).
2. Tail-only changes: price them with MRR value per rank (rank 2 = 0.5, 3 = 0.333 ...) and the board fact that in the weak group
   the answer is rank 1 or absent.
3. Script input: a small CSV (name, public_score, n_r1_changed, n_tail_changed) -> table sorted by P(private > copy), and the best PAIR
   (two picks, correlated if they share changes). Fill it now with what we know (count changed lists where the notebook audits give it:
   grep work/ and research/ for *_audit.json and submission csv diffs vs p531s), leave pending rows blank.
4. Self-test with asserts (copy itself -> P = 0; a variant with +0.004 public and 3 changed lists -> P high).
