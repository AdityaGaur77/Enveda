Next task (Task D): check the V10-ratio guard with the real Kaggle code.

Background:
- Task C (analysis/deepseek/c13_c.md) found one MAYBE: in cell 41 of kaggle/p531wcap, line 164,
  old:             if arm == 'b' and not fused > 0:
  new:             if arm == 'b' and not (fused > 0 and rc[0] >= 2.0 * rl[0]):   # c13 V10-ratio guard
  It priced +0.5 units on r5 clean, but it rests on 1 bad list.
- Task B found that the H-bond rule looked good on a rough score scale, then fell to 0 with the real code. The guard may have the same problem.
- work/c13_b_parity.py runs the real shipping cell 41 code on the r5 bench. work/c13_b_cell.py is a safe "run after c2" template.

Do this:
1. Run the guard through work/c13_b_parity.py with the real cell 41 code of p531wcap, at caps 30 and at caps 50 (both groups).
2. Report fixes/hurts, units, both halves, and a 2000-draw same-size random-drop control.
3. Check the ratio at 1.5, 2.0 and 3.0. If the result flips sign between these values, say so: it means the 2.0 is fit to one list.
4. Check that rc[0] and rl[0] are V10 scores on the same scale for every list (no NaN, no zero, no negative). Say what happens when rl[0] is 0 or negative.
5. Start the report with GO or NO-GO and one line why. Give the exact old/new text for the GO version.

Rules: do not edit anything under kaggle/ or HANDOFF.md. Do not push, submit or post on Kaggle. Do not download files.
Write the report to analysis/deepseek/c13_d.md.
