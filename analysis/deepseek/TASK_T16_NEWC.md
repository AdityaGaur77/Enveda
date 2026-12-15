# T16_NEWC: popularity / prior hail mary.
Read analysis/deepseek/BRIEF_1213.md first (all, incl. 19:00Z update). Before idea search read C:/Users/adity/.claude/skills/antialgorithm/SKILL.md and follow it.
Rules: write only under analysis/deepseek/ and work/t16_*. Never edit kaggle/ or HANDOFF.md. Never push or submit to Kaggle. Never download files.
Bench: r5 clean 116 lists, analysis/deepseek/work/c13_b_parity.py (real cell 41) + data in analysis/deepseek/work/. Always add a jitter control (same number of random swaps).
Idea class: in CASMI, the true molecule is often the better-known one (more PubChem references, patents, natural-product DB hits, or seen in training).
Job: check what prior signals already exist inside the Kaggle inputs (dataset_sources in kaggle/p531wcap/kernel-metadata.json; local copies under data/ and work/)
- e.g. candidate counts, training-set InChIKey14 frequency, organism/NP-DB membership. On r5 clean: when rank 1 and rank 2 are a close call (small fused margin),
how often is the true one the more "popular" one? Price a rank-1 swap rule "swap to rank 2 if rank 2 is much more popular AND 4/4 neural agree (or margin small)".
Report: analysis/deepseek/t16_newc.md. First line GO / MAYBE / NO-GO. At most 2 ideas, each = cell index + exact old text + new text on kaggle/p531wcap + price + risk.
