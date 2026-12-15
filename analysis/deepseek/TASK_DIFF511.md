# Task: find every structural difference between our best notebook and the top public notebooks

Context: Kaggle competition "Enveda CASMI 2026 - Molecule ID From Mass Spectra". Our best notebook is
`kaggle/a511-nist/casmi26-a511-nist.ipynb` (public LB 0.511). The public notebooks in
`ref_notebooks/top511/<author>__<slug>/*.ipynb` score 0.510-0.511. They share one upstream, but each adds or
changes a few cells. Small structural add-ons (+0.002..0.004 each) are the only changes that have ever helped us, so
we want the full list of add-ons our notebook does NOT have.

Work in `C:\Users\adity\Downloads\Enveda`. Python with numpy/pandas: `py -3.11 -I -X utf8`.

## Steps
1. Write `analysis/deepseek/diff511.py`. For each notebook in `ref_notebooks/top511/*/*.ipynb`, compare its CODE cells
   with the code cells of `kaggle/a511-nist/casmi26-a511-nist.ipynb`:
   - a cell whose source is identical to some cell in ours: same;
   - otherwise find our most similar cell (difflib ratio on the first 3000 chars) and record the changed lines
     (unified diff, at most 40 lines), or record the cell as NEW if nothing is >= 0.5 similar.
   Ignore cells that only draw figures or print tables (matplotlib / display code, no file writes to submission.csv).
   Also extract from each notebook's first markdown cell any claimed score and the parent notebook it says it copies.
2. Run it. Save the raw output to `analysis/deepseek/diff511_raw.txt`.
3. Read the differences and write `analysis/deepseek/diff511_report.md` with ONE table row per distinct change:
   | change | which notebooks have it | what it does (1 line, from the code and its comments) | does it touch rank 1? |
   | knob or new cell | exact code location (notebook, cell index, first line of the cell) |
   Group the same change across notebooks into one row. Put changes that touch rank 1 first.
4. At the end list the 3 changes you think are most likely to add a molecule at rank 1, and why.

## Rules
- Only create files under `analysis/deepseek/`. Do not edit any other file. Do not delete anything.
- Do not run Kaggle commands, do not push, do not submit, do not use any Kaggle account.
- Do not send repository content to any web service. No web requests are needed for this task.
- When done, reply with the path of the report and a 10-line summary.
