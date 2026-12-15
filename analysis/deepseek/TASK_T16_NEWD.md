# T16_NEWD: error anatomy hail mary.
Read analysis/deepseek/BRIEF_1213.md first (all, incl. 19:00Z update). Before idea search read C:/Users/adity/.claude/skills/antialgorithm/SKILL.md and follow it.
Rules: write only under analysis/deepseek/ and work/t16_*. Never edit kaggle/ or HANDOFF.md. Never push or submit to Kaggle. Never download files.
Bench: r5 clean 116 lists, analysis/deepseek/work/c13_b_parity.py (real cell 41) + data in analysis/deepseek/work/. Always add a jitter control (same number of random swaps).
Job: on r5 clean, take every list where wcap's rank 1 is wrong but the truth is in ranks 2-5. For each, write what the truth vs rank 1 look like:
same formula? stereo/tautomer/positional isomer? mass error ppm? adduct? which scorer (V10, V9, CP, V11, ICE, GL, lib) ranked the truth higher?
Find one pattern that covers several errors and almost no correct rank-1 lists (count both). Turn it into a one-line rule in cell 41 or cell 37.
Report: analysis/deepseek/t16_newd.md. First line GO / MAYBE / NO-GO. Table of the errors first, then at most 2 ideas, each = cell index + exact old text + new text on kaggle/p531wcap + price + risk.
