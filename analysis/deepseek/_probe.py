import sys
sys.path.insert(0, 'analysis/deepseek')
import r14_pick as R

c = R.calibrate()
print("alpha", c["alpha"], "f1", c["f1"], "g", c["g"])
print("dp tail", R.tail_model((2, 4, 6), c))
print("dpt tail", R.tail_model((23, 24, 25), c))
print("dp row", R.row_probs(0, 400, -0.013, (2, 4, 6), c))
print("dpt row", R.row_probs(0, 400, 0.0, (23, 24, 25), c))
