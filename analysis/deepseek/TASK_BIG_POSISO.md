# Big idea job F: are the missing truths near-isomers of what is already in the list?
Read `analysis/deepseek/TASK_BIG_COMMON.md` first. GLM studies virtual one-step derivatives (VT, mass-changing
edits) and DeepSeek studies other databases. You study a third angle: SAME-FORMULA neighbours.
Candidate lists are mass-filtered, so in class 3 the list usually holds the right formula but not the truth.
If the truth is often a positional isomer of a list member (same scaffold, a substituent / glycoside / methoxy
moved, or a double bond / ring position shifted), then enumerating positional isomers of the top 1-3 candidates
could bring the truth into the list.

## Steps (leak-free molecules only: sanpier validation split, timsTOF stratum separately; reuse class-3 sets from
`analysis/class3/`, `analysis/r1bench/` or work/hardbench - say which)
1. For each class-3 molecule: the max Tanimoto (Morgan r2) between the truth and the list members of the same
   formula, and whether some list member has the same Murcko scaffold or the same atom-environment multiset.
2. Classify the truth-vs-best-member relation: positional isomer (same scaffold + same substituent set),
   stereo/tautomer only (should not happen: scorer strips these), ring/scaffold change, unrelated.
3. Share of class-3 truths that are positional isomers of the rank-1 / top-3 candidates. Try a simple RDKit
   enumerator (move each substituent to every other allowed aromatic/ring position of the top-3 candidates) and
   measure: truth reached? how many new isomers per molecule (decoy load)?
4. If reached often: can the pipeline's scorers rank the truth above its new isomer decoys? Use any cheap local
   scorer (frag_def-style fragment coverage, or the sanpier model in `ext/sanpier__casmi-spectrum-model-v1` on CPU).
5. Write `analysis/deepseek/big_posiso.md` with the GO/NO-GO number.
