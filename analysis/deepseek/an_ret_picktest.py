import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import an_ret_bench as b

pool = [dict(libkey=f"K{i}", modcos=c, ent=e, nl=n, jac=j) for i, (c, e, n, j) in enumerate([
    (0.90, 0.00, 0.10, 0.10),
    (0.80, 0.00, 0.50, 0.12),
    (0.70, 0.30, 0.05, 0.40),
    (0.60, 0.20, 0.40, 0.20),
    (0.55, 0.10, 0.30, 0.30),
    (0.50, 0.25, 0.35, 0.25),
])]
f = {c: np.asarray([p[c] for p in pool]) for c in ("modcos", "ent", "nl", "jac")}
for arm in b.ARMS:
    print(f"{arm:8s}", [pool[i]["libkey"] for i in b.pick(arm, f)])
tt = np.array([0.1, 0.2, 0.2, 0.9, 0.2, 0.2])
print(f"{'orc':8s}", [pool[i]["libkey"] for i in b.pick("orc", f, tt)])
