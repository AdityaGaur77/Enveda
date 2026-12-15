# Task: turn your audits1130 Changes 1 and 3 into exact, verified string replaces

You wrote `analysis/deepseek/audits1130.md`. Changes 1 (stereo-strip in Stage 7's `_to_k14`) and 3 (1% intensity
floor in the Stage 7 extlib cosine) must become exact string replacements on the notebook JSON text of
`kaggle/a511-nist-ext2/casmi26-a511-nist-ext2.ipynb` (this is a511-nist with extlib2 on; Source C has its own
peak mask too, so Change 3 must cover Sources A, B and C).

## Steps
1. Write `analysis/deepseek/patch1130.py` that defines two lists of (old, new) pairs in Python, `P_STEREO` and
   `P_FLOOR`, where `old` is a substring of the notebook's cell source text (as the notebook stores it: the code
   cell source joined into one string; our builder does `str.replace(old, new)` on each code cell's joined source).
2. The script must load the notebook, check every `old` occurs EXACTLY once across all code cells, apply the
   replaces to a copy in memory, check each patched cell still parses (`ast.parse`), and print OK/FAIL per pair.
   Write the patched notebook only to `analysis/deepseek/work/patch1130_check.ipynb`.
3. Keep indentation exactly right (Stage 7 uses 2-space and 6-space blocks; look before you write).
4. Reply with the script's output and a 5-line summary.

## Rules
- Create files only under `analysis/deepseek/`. Edit nothing else. No Kaggle, no web, no push/submit.
- Python: `py -3.11 -I -X utf8`.
