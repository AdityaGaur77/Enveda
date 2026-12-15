# Task: adduct agreement at rank 1

Kaggle code competition "Enveda CASMI 2026 - Molecule ID From Mass Spectra" (MRR@25 on the InChIKey first block).
Work in `C:\Users\adity\Downloads\Enveda`. Best notebook: `kaggle/a511-nist/casmi26-a511-nist.ipynb` (public 0.511).

## Idea
Some test molecules have spectra in BOTH ionization modes (e.g. [M+H]+ and [M-H]-), or several adducts. The true
structure must give the same neutral mass for every adduct. The notebook has a "dual-mode [M+H]+/[M-H]- neutral-mass sync"
step, but (per its author) it acts on ranks 2-25 only. We want to know if the same check, applied to rank 1, would ever
demote a rank-1 candidate whose exact mass does NOT fit all of the molecule's adduct/precursor pairs (within ~10 ppm),
in favour of the best-ranked candidate (ranks 2-5) that fits all of them.

## Steps
1. Find the dual-mode mass sync cell in the notebook (search the code cells for "dual", "sync", "neutral", "[M-H]-").
   Write down in `analysis/deepseek/adduct1_notes.md`: what it does exactly, which ranks it touches, and why rank 1 is excluded.
2. Measure how often it could matter, on `data/train.parquet` grouped by molecule (`inchikey14`): what share of molecules
   have >= 2 different adducts; for the truth (`normalized_smiles`), how often its mass fits all of them within 10 ppm
   (should be ~96%+; adduct mislabels exist); and how often a SAME-FORMULA wrong candidate would fail (it never would:
   same formula = same mass, so say clearly whether this check can ever separate isomers).
3. If the check can only catch wrong-FORMULA rank-1 answers, estimate how often the pipeline's rank 1 has the wrong formula:
   search HANDOFF.md and analysis/ for any measurement of wrong-formula rank-1 rate (e.g. "formula", "mass rank-1 rule",
   "MASS_LEAD_OFF"). The notebook already has a mass rank-1 rule (cell starting "# ── v8 · mass rank-1 rule"); explain how
   it differs from this idea and whether this idea adds anything.
4. Verdict in `analysis/deepseek/adduct1_notes.md`: worth building or not, with the numbers.
5. Only if worth building: write `kaggle/p500/adduct1_cell.py` (a new file; a cell appended last; fail-closed in the rerun,
   dry in the commit run; audit json + print `[adduct1]`) and a local test on copies of files under
   `analysis/deepseek/work/` (create it).

## Rules
- Create files only under `analysis/deepseek/` and the single new file `kaggle/p500/adduct1_cell.py`. Edit nothing else.
- No Kaggle commands, no push, no submit, no Kaggle account. Do not send repository content to web services.
- Python: `py -3.11 -I -X utf8` (numpy/pandas/pyarrow); `py -3.14 -X utf8` without -I has rdkit.
- Read train.parquet with pyarrow, only the columns you need (it is 3 GB).
- Reply at the end with a 10-line summary and the verdict.
