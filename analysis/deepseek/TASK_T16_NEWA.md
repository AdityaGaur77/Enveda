# T16_NEWA. Read analysis/deepseek/BRIEF_1213.md first (all, incl. 19:00Z update). Before idea search read C:/Users/adity/.claude/skills/antialgorithm/SKILL.md and follow it.
Rules: write only under analysis/deepseek/ and work/t16_*. Never edit kaggle/ or HANDOFF.md. Never push or submit to Kaggle. Never download files.
Board fact: every guard that keeps only arm-b swaps with rc[0] >= 1.5*rl[0] lost all 3 public winning swaps (0.543 -> 0.531).
So the hidden-set winners are "close calls": the challenger only slightly beats the leader on V10, yet all 4 neural scorers agree.
Job: find a NEW gate or a NEW list group (not arm a/b slices, not caps, not V10 ratio guards, not lib guard, not fused gate - those are tested)
where the same "close call + 4/4 agreement" pattern exists and today gets no swap. Examples to explore (pick your own too):
rank 1 vs rank 2 when rank 2 is a stereo/tautomer of rank 1; lists where ICE and GL disagree; lists dropped by C2_BAD; rank-1 swaps in the fallback branch.
Price each on r5 clean (116 lists) with analysis/deepseek/work/c13_b_parity.py + a jitter control of the same swap count.
Report: analysis/deepseek/t16_newa.md. First line GO / MAYBE / NO-GO. At most 2 ideas, each = cell index + exact old text + new text on kaggle/p531wcap + price + risk.
