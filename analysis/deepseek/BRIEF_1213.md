# BRIEF 12-13 (T14_* agents). Read BRIEF_1212.md and BRIEF_1212B.md first; all their rules hold. Base = kaggle/p531wcap = 0.543 (best).
Deadline 12-14. Do not edit kaggle/ or HANDOFF.md. Do not push, submit, post or download. Write only under analysis/deepseek/.
Price only on r5 clean (116 lists, research/r1213/ft/hold_keys.txt, n1_leakfree.py framework), md5 halves, 2000-draw same-size jitter control.
All T13 (t13_*.md) and c13_a/b/c (c13_*.md) are NO-GO except: c13_c MAYBE V10-ratio guard on arm b (cell 41 L164,
`if arm == 'b' and not (fused > 0 and rc[0] >= 2.0 * rl[0]):`) and c13_pex (p531px: demote a published-example molecule at rank 1 when no strong lib match).
Board queue (not scored yet): wc50 (arm-b caps 50 both), wcu (no cap), wc50n (50 non-weak only), wc50w (50 weak only), wcn (wcap+neon17),
wcn50, px, wcg (wcap+guard 2.0), wc50ng (wc50n+guard), wc50g (wc50+guard), wcg15 (wcap+guard 1.5). Do not propose these again.
Useful tools: work/c13_b_parity.py runs the REAL shipping cell 41 on the r5 bench (use it; rough rescaled proxies lied in c13_b). work/c13_b_cell.py = safe post-c2 cell template.
Report: first line GO / MAYBE / NO-GO; at most 2 ideas; each = exact cell index + old text + new text on kaggle/p531wcap + price + risk.
UPDATE 12-13 04:30Z: board ties at 0.543 for wcu, wc50n, wc50, wcn. T14 results: GUARD NO-GO, ARMA NO-GO, PX NO-GO, WILD MAYBE (p531wsk = skip cell-37
4-paradigm fallback re-sort, now queued), FINAL GO (picks wcap + wca). Queued on GPU now: wcg, wc50w, wc50g, wcg15, wsk. Do not re-propose any of these.
UPDATE 12-13 19:00Z: board: every V10-ratio guard (wcg 2.0, wcg15 1.5, wcg3 3.0, wc50g, wgsk, wr3g) = 0.531, so the 3 public winning arm-b swaps have rc[0] < 1.5*rl[0].
wsk, wr3, wc50w = 0.543. Running now (CPU): wr3i, wski, wc50gi, wgi3 (inverse guard: swap only when rc[0] < X*rl[0]),
hlib (kaggle/p531hlib: arm b ignores lib guard 0.825, caps 400), hnf (kaggle/p531hnf: arm b no fused>0 gate, caps 400). Do not re-propose these.
