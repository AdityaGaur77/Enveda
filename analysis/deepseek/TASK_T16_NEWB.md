# T16_NEWB. Read analysis/deepseek/BRIEF_1213.md first (all, incl. 19:00Z update). Before idea search read C:/Users/adity/.claude/skills/antialgorithm/SKILL.md and follow it.
Rules: write only under analysis/deepseek/ and work/t16_*. Never edit kaggle/ or HANDOFF.md. Never push or submit to Kaggle. Never download files.
Job: broad hunt OUTSIDE the swap cell 41. Read the cells of kaggle/p531wcap/*.ipynb (cell 37 is base64+zlib in _E160_CELL35_Z; decode it).
List every hard threshold, top-k cut, ppm window, and early-exit in the pipeline before cell 41. For each, say whether the true answer could be lost there
(cut out of the 25 list, or never a candidate). Then estimate on r5 clean (116 lists, analysis/deepseek/work/) how many true answers sit at rank 26-50
or are dropped by each cut. Find the 1-2 cuts where a one-line change brings back the most true answers into the top 25 without moving rank 1.
Report: analysis/deepseek/t16_newb.md. First line GO / MAYBE / NO-GO. At most 2 ideas, each = cell index + exact old text + new text on kaggle/p531wcap + price + risk.
