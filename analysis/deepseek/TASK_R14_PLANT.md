# TASK R14_PLANT — a third "is it a plant natural product?" rule in the NPX/E180X family
Rules: write only under analysis/deepseek/. Never touch kaggle/ or HANDOFF.md. No push/submit. Never post.
Read SKILL_RULE.txt (antialgorithm) first. Report: analysis/deepseek/r14_plant.md (first line GO or NO-GO). Work all night; save partial results often.

BOARD FACTS: p531s 0.531. NPX off -> 0.526, E180X off -> 0.526 (each worth ~+0.005 on the hidden set).
The hidden set = 400 timsTOF spectra from Enveda plant-extract work. Popularity priors LOST (-0.064). ISDB-LOTUS as a
spectrum scorer was NO-GO offline (gain = LOTUS membership), but offline benches have a membership artifact, so membership
rules cannot be judged offline - only their fire counts and their sanity can.

Question: is there a cheap rank-1 rule from the same family that the board would reward? Candidates to check (pick others
if facts point there): LOTUS occurrence in Plantae (vs fungi/bacteria/marine), plant-family-typical scaffolds
(NPClassifier pathway/superclass of the candidate vs the leader), "not plant" demotion (microbial/marine-only NPs, peptides,
lipids typical of media), glycoside/sugar-loss consistency. Data: data/isdb/*.mgf (LOTUS ids in the headers), COCONUT/LOTUS
tables under data/ and ext/ (grep), analysis/deepseek/bench_npc_types.csv.

Steps:
1. For the local lists we have (grep for p531s local outputs under work/ and analysis/; also v69 bench lists), count how
   often rank 1 is not a plant NP while a plant NP sits in ranks 2-5. This is the fire count.
2. Write the rule as a small self-contained python function (input: list of SMILES/InChIKeys for one molecule, plus the
   tables; output: new order; rank-1 swap only, at most rank 2-5 -> 1) in analysis/deepseek/r14_plant_cell.py with an
   assert self-test, plus what data files it needs (must be uploadable to Kaggle as a dataset < 500 MB).
3. Price it where possible (bench_npc, timsTOF clean), with a random-jitter control, and say plainly where the bench cannot judge it.
4. GO = a rule with a sane fire count (5-40 of 400), a clear reason, and no bench loss. Give the exact cell to insert in p531s
   (where: after cell 25 E180X, before e160 cell 37) so the main session can build the probe.
