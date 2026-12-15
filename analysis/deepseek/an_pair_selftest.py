"""AN-PAIR sanity check on synthetic spectra: features are finite and ordered as expected."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import an_pair_feats as pf  # noqa: E402


def spec(mz, inten):
    a = np.sqrt(np.asarray(inten, np.float64))
    a /= np.linalg.norm(a)
    return np.asarray(mz, np.float64), a


def modcos(qmz, qamp, qprec, lmz, lamp, lprec, tol=pf.TOL):
    i = j = 0
    s = 0.0
    while i < len(qmz) and j < len(lmz):
        d = qmz[i] - (qprec - lprec) - lmz[j]
        if d < -tol:
            i += 1
        elif d > tol:
            j += 1
        else:
            s += qamp[i] * lamp[j]
            i += 1
            j += 1
    return s


cases = {}

# 1. identical precursor, identical peaks
mz = np.array([50.0, 100.0, 150.0, 200.0])
in_ = np.array([100.0, 60.0, 30.0, 10.0])
qmz, qamp = spec(mz, in_)
lmz, lamp = spec(mz, in_)
cases["self"] = (qmz, qamp, 250.0, lmz, lamp, 250.0)

# 2. same fragments, 1 Da shifted precursor (the modified-cosine case)
qmz, qamp = spec(mz + 1.0, in_)
lmz, lamp = spec(mz, in_)
cases["shift"] = (qmz, qamp, 251.0, lmz, lamp, 250.0)

# 3. unrelated peaks
qmz, qamp = spec(mz, in_)
lmz, lamp = spec(mz + 37.0, np.array([10.0, 100.0, 20.0, 5.0]))
cases["other"] = (qmz, qamp, 250.0, lmz, lamp, 250.0)

rows = {}
for name, (qmz, qamp, qp, lmz, lamp, lp) in cases.items():
    mc = modcos(qmz, qamp, qp, lmz, lamp, lp)
    cnt = len(pf._match_idx(qmz - (qp - lp), lmz))
    f = pf.pair_features(qmz, qamp, qp, lmz, lamp, lp, mc, cnt)
    f["ent"], f["nl"], f["jac"] = 0.0, 0.0, 0.0
    pf.finalize(f, 0.5, 0.5, 0.5)
    v = pf.to_vector(f)
    rows[name] = (f, v)

for name in ("self", "shift", "other"):
    f, v = rows[name]
    print(f"{name:6s} modcos={f['modcos']:.3f} plain={f['cos_plain']:.3f} bin={f['cos_bin']:.3f} "
          f"jac={f['frac_q_matched']:.2f}/{f['frac_l_matched']:.2f} "
          f"shifted={f['shifted']:.0f} finite={np.isfinite(v).all()}")

assert rows["self"][0]["modcos"] > 0.999, "self modcos"
assert rows["self"][0]["cos_plain"] > 0.999, "self plain"
assert abs(rows["self"][0]["frac_q_matched"] - 1.0) < 1e-9
assert rows["shift"][0]["modcos"] > 0.999, "shifted modcos must survive the precursor shift"
assert rows["shift"][0]["cos_plain"] < 0.5, "plain cosine must miss on a shifted spectrum"
assert rows["other"][0]["modcos"] < 0.2, "unrelated modcos"
assert all(np.isfinite(v).all() for _, v in rows.values()), "non-finite feature"
print("ok", len(pf.FEATS), "features")
