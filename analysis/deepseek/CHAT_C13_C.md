Next task (Task C): open research for winning ideas, and ways to grow our current winner.

Context:
- Best board score 0.543 = kaggle/p531wcap. Gold is about 0.546. The leader has 0.591. Deadline 2026-12-14 (about 2 days, 5 board slots per UTC day).
- The current winner is the arm-b swap in cell 41: on ICE-covered lists, move rank 2 to rank 1 when 4 of 4 neural scorers agree. Raising its caps 15 -> 30 gave one rank-1 flip (+0.004). Your Task A showed why: the hidden set has about 400 lists, so the caps cut off swaps there.
- 5 CPU tests are already in the queue: arm-b cap 50 (both), no cap, 50 non-weak only, 50 weak only, wcn+50. Do not repeat them.
- Dead ideas (do not repeat): TNP fine-tune, neon17 scorer weights, slot order, tail, weights, arm c, multi-scorer mean vs median, subformula weight, blind order, library near-miss, negative evidence, P1/P2 from Task A. See analysis/deepseek/t12_*.md, t13_*.md, t13a_armc.md, c13_a.md.

Part 1: grow the winner.
- The cap result says the hidden set has many more swap candidates than our benches show. Find other limits or thresholds in the same swap path that may also bind only at 400 lists (counts, top-k cuts, per-group budgets, margin floors, C2_LIB_GUARD). List each one, its value, and how often it would bind at 400 lists (scale from r5 rates).
- Find the "wrong-spectrum" or risk filter from your research report (Idea 3) and say whether it can make a no-cap swap safer. Give the exact rule.
- Check if a 3-of-4 vote with a strict margin can add swaps safely. Price it on r5.

Part 2: new winning ideas.
- Search widely: the CASMI26 Kaggle discussion (read only, all pages, last 7 days), public notebooks, 2025-2026 papers on MS/MS structure ranking among same-formula candidates, and how top teams in past CASMI contests chose rank 1.
- Use the antialgorithm skill at C:\Users\adity\.claude\skills\antialgorithm\SKILL.md before you pick ideas: name the obvious idea first, then look past it.
- Keep only ideas that can ship as a small change to an existing notebook cell within 2 days. Rank them by expected rank-1 flips on 400 hidden lists.

Pricing:
- Price on the leak-free r5 clean bench (116 lists) only, with a jitter control (same-size random swap, 2000 draws). Report units, fixes/hurts, and both halves.
- If r5 cannot price an idea (too few lists fire), say so, and give the scaled fire count at 400 lists and a reason it should help.

Rules (same as before):
- Do not edit anything under kaggle/ and do not edit HANDOFF.md.
- Do not push to Kaggle, do not submit, do not post on Kaggle.
- Do not download files.
- Write your report to analysis/deepseek/c13_c.md. Start it with the top 3 ideas, each marked GO / MAYBE / NO-GO with one line why.
- For each GO, give the exact cell index, old text and new text, so the main session can build it with kaggle/tools/mkprobe.py.
