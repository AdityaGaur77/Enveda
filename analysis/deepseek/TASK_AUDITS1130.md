# Task: mine 3 public analysis notebooks for actionable ideas

Competition: Enveda CASMI 2026 (MRR@25 on the InChIKey first block, ~125 public molecules). Our best 0.511.
Read `analysis/DEEPSEEK_BRIEF.md` first for what we already know and tried.
Notebooks (pulled from Kaggle): `ref_notebooks/new1130/pablodiegoo_*`, `ref_notebooks/new1130/orel1986_*`,
`ref_notebooks/new1130/bytetraveller_*` (read the .ipynb JSON: markdown, code and any saved outputs).

## Steps
1. For each: summarise its findings in 5 lines (numbers included).
2. The tautomer audit matters most: if the truth and our rank 1 are tautomers (or stereo/charge variants), the
   InChIKey first block can still differ, or can match. Find: does it show cases where a candidate list holds the
   truth only as a different tautomer/protonation form, so its first block differs? How often? Is there a fix
   (e.g. canonical-tautomer dedupe, or adding the tautomer's key to the list at the next rank)?
3. Check whether `kaggle/a511-nist/casmi26-a511-nist.ipynb` already does that fix (search for tautomer,
   TautomerEnumerator, dedupe, first block / ik14 handling of duplicates in the final list).
4. Write `analysis/deepseek/audits1130.md`: findings, and a ranked list of at most 3 concrete changes to a511-nist
   that are NOT already in it, each with expected effect and exact code to add.

## Rules
- Create files only under `analysis/deepseek/`. Edit nothing else.
- No Kaggle commands, no push, no submit, no web. Do not send repository content to web services.
- Python: `py -3.11 -I -X utf8`; `py -3.14 -X utf8` (no -I) has rdkit. Reply at the end with a 10-line summary.
