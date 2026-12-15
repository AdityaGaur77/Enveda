import sys
sys.path.insert(0, 'analysis/deepseek')
import r14_pick as R

c = R.calibrate()
for pr in ("coin", "history", "stage"):
    xe = R.row_probs(333, 0, -0.005, None, c, pr)
    pos = R.row_probs(27, 0, -0.004, None, c, pr)
    neu = R.row_probs(333, 0, 0.0, None, c, pr)
    print(pr, "xe", {k: round(float(v), 4) for k, v in xe.items()},
          "pos", round(float(pos["P_win"]), 4),
          "neutral333", round(float(neu["P_win"]), 4))
