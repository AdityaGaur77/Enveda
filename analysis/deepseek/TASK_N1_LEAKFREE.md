# N1_LEAKFREE (overnight 12-11/12). Read BRIEF_1211.md first; all its rules hold.
New fact (research/r1213/FT_FOR_MAIN.md sec 4b): the FINAL V9/V10/V11/CP checkpoints trained on ALL 195 web1208/v69
bench molecules and on 103/104 r8 molecules. So every neural-vote price on v69 or r8 is inflated. r5 clean is the
leak-free set (research/r1213/ft/hold_keys.txt, analysis/deepseek/work/r5_*).
Job: re-price on r5 clean ONLY (random-jitter control >=100 draws, 50/50 md5 halves) these held/pending rules:
 1. r2d: kaggle/p531r2d cell 41 (3-of-4 neural vote on non-weak [M+H]+ lists, cap 30) vs r2b (4-of-4).
 2. r2x: kaggle/p531r2x cell 41 (r2d + weak 4-of-4, cap 15).
 3. ISV: research/r1213/isdb_cell.py (ISDB rank-1 vote; needs work/ds_isdb pack).
 4. if time: SIB (research/r1211/sib_cell.py), NET (research/r1211/net_cell.py), PS-T (kaggle/tools/build_pst.py).
Read the code (kaggle/ is read-only for you). If r5 lacks a needed input (e.g. neural z for all 4 models), say exactly
what is missing and price what you can. Report: analysis/deepseek/n1_leakfree.md. First line GO/NO-GO, then one table:
rule | fires | fix/hurt | units | halves | jitter p95 | verdict. Units = MRR@25 x n on InChIKey14.
