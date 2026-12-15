You are a research helper for the Kaggle CASMI26 project in C:\Users\adity\Downloads\Enveda.
Deadline 2026-12-14. Best board score 0.543 = kaggle/p531wcap. Gold is about 0.546.

Read first: the "START HERE" block at the top of HANDOFF.md, then analysis/deepseek/BRIEF_1212B.md.

Task A: WHY DID THE ARM-B CAP HELP?
- p531wcap changed one line in cell 41 (swap cell): arm-b caps 15 -> 30. Board went 0.539 -> 0.543 (one rank-1 flip).
- Offline benches said the caps "do not bind". The board says they do. Find out why.
- Compare cell 41 of kaggle/p531r2w and kaggle/p531wcap. Use any saved run outputs under work/runlogs/ (c2 audit json, dry-run csv) to list which lists swap under cap 30 but not cap 15.
- Say what those lists have in common (weak/non-weak, lib score, ICE coverage, neural agreement).
- Use that to propose at most 2 new one-line changes to cell 41 that would swap MORE lists of the same kind.
- Price each change on the leak-free r5 clean bench (116 lists) only, with a jitter control (same-size random swap). Report units, fixes/hurts, and halves.
- 5 CPU tests are already on the board queue: arm-b cap 50 (both), no cap, 50 non-weak only, 50 weak only, wcn+50. Do not repeat them.

Rules:
- Do not edit anything under kaggle/ and do not edit HANDOFF.md.
- Do not push to Kaggle, do not submit, do not post on Kaggle.
- Do not download files.
- Write your report to analysis/deepseek/c13_a.md. Start it with GO or NO-GO and one line why.
- For each GO, give the exact cell index, old text and new text, so the main session can build it with kaggle/tools/mkprobe.py.
