# T16_SLOTS. Read analysis/deepseek/BRIEF_1213.md first (all of it, incl. the 19:00Z update).
Rules: write only under analysis/deepseek/ and work/t16_*. Never edit kaggle/ or HANDOFF.md. Never push or submit to Kaggle.
Job: we have 5 last board slots. Candidates: wgi15, wc50gi, wski, wr3i, wgi3, hlib, hnf (dirs kaggle/p531<name>, cell 41 differs from wcap/wcu).
Use analysis/deepseek/work/c13_b_parity.py (the REAL shipped cell 41 on the r5 clean bench, 116 lists) to run each candidate's cell 41.
For each: number of arm-b swaps, net rank-1 wins minus losses vs wcap, MRR delta, and a jitter control (same count of random swaps).
Also: how many swaps each candidate shares with wcap (overlap) - more NEW swaps = more upside on the hidden set.
Use the board fact: winners have rc[0] < 1.5*rl[0]. Rank the 7 candidates for the 5 slots.
Report: analysis/deepseek/t16_slots.md. First line = ranked list. Keep it short.
