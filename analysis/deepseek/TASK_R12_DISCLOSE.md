# TASK R12_DISCLOSE — what do the top teams use that we do not?
Rules: write only under analysis/deepseek/ and research/scrape/. Never touch kaggle/ or HANDOFF.md. No push/submit. Never post anything.
Read SKILL_RULE.txt. Report analysis/deepseek/r12_disclose.md, first line FOUND / NOTHING.
Tool: scrapling is installed. `python research/scrape/fetch.py <url> <outname> [wait_ms]` renders a Kaggle page (StealthyFetcher)
and writes <outname>.txt and <outname>.links (run it from research/scrape/). Be gentle: one page at a time, 5 s apart.
1. Discussion list: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion?sort=published
   (and further pages / sort=hotness). Collect every "External Data ... Disclosure" topic (there are dozens, posted 12-07..12-10).
2. Leaderboard: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/leaderboard (public). Get team names + scores.
3. Match each disclosure author/team to its LB score. For teams >= 0.535, list every dataset, spectral library, model, tool.
4. Our stack = kaggle/p531s/kernel-metadata.json dataset_sources + the public jnliang V7-V11 scorers + sanpier + ICEBERG/GLACIER.
   List assets used by >=2 top teams (or the top 5) that we do NOT use (e.g. TIMS-Bench, ISDB-LOTUS in-silico, MS2DeepScore,
   DreaMS, MIST, CFM-ID, SIRIUS/CSI:FingerID, NPAtlas, specific Kaggle datasets). For each: what it is, licence, size,
   whether a Kaggle dataset copy exists, and how it could enter our pipeline (retrieval source? reranker? library?).
