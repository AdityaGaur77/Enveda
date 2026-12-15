# Task: diff the 8 newest public notebooks against our best

Same job as your earlier diff511 report (analysis/deepseek/diff511_report.md), on new notebooks.
Our best: `kaggle/a511-nist/casmi26-a511-nist.ipynb` (public 0.511).
New notebooks (titles claim 0.512-0.522; titles are often hype): every `.ipynb` under
`ref_notebooks/new1130/` EXCEPT the 3 analysis notebooks (pablodiegoo_*, orel1986_*, bytetraveller_*).
Some are byte-identical copies: check sizes/hashes first and diff each unique one once.

## Steps
1. For each unique notebook, list every code difference vs a511-nist (new cells, removed cells, changed knobs).
   Ignore markdown, prints and comments.
2. Drop changes we already have or already tested. Already tested and closed (do not propose again): VT knobs
   (c1 1.0/1.15/1.25, fill 3-12/6-8/none, kmax 1/15, nbe, lp j1), NPL prior, graft, negmode, RR8 full reranker,
   AXV gate, 3rd VT scorer (s3), cespread, NPX_ALT_MIN 0.64, NPX_LAM 0.27.
3. For each change left: what it does, whether it can change rank 1 (rank 1 is ~0.44 of the 0.51), and the exact
   old/new text so it can be applied as a string replace on a511-nist.
4. Write `analysis/deepseek/diff1130_report.md`: a table of the new changes, ranked by promise, with the
   replace strings. Say plainly if there is nothing new.

## Rules
- Create files only under `analysis/deepseek/`. Edit nothing else.
- No Kaggle commands, no push, no submit, no web. Do not send repository content to web services.
- Python: `py -3.11 -I -X utf8`. Reply at the end with a 10-line summary.
