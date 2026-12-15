"""Small deterministic checks for AN_XADD routing and exact-list arithmetic."""
import numpy as np

import an_xadd_retrieval as xr
from analog_variants import merged_rank


def main():
    ns = xr.notebook_helpers()
    xr.self_test(ns)
    peaks = np.array([80., 110., 150., 210., 260., 330.])
    amp = np.full(6, 1 / np.sqrt(6))
    q = (peaks, amp, 500.0)
    delta = xr.SHIFT["[M+Na]+"] - xr.SHIFT["[M+H]+"]
    na = (peaks + delta, amp, 500.0 + delta)

    def entry(spec, ik):
        m, w, p = spec
        return dict(ptr=np.array([0, len(m)]), bins=np.rint(m * 100).astype(np.int64), amp=w,
                    prec=np.array([p]), ik=np.asarray([ik], dtype=object))

    library = {ad: dict(ptr=np.array([0]), bins=np.zeros(0, dtype=np.int64), amp=np.zeros(0),
                        prec=np.zeros(0), ik=np.asarray([], dtype=object)) for ad in xr.ADDUCTS}
    library["[M+H]+"] = entry(q, "NATIVE")
    library["[M+Na]+"] = entry(na, "SODIUM")
    spectra = {"Q": {"[M+H]+": q}}
    baseline = ns["library_raw_edges"](spectra, library)
    routed = xr.cross_edges(ns, spectra, library)
    native = [e for e in routed if e[2] == e[3]]
    assert len(baseline) == len(native) == 1, (baseline, native)
    b, n = baseline[0], native[0]
    assert b[0] == n[0] == "Q" and b[1] == n[1] == "NATIVE"
    assert abs(b[3] - n[4]) < 1e-12 and b[4] == n[5] == 6
    sodium = [e for e in routed if e[3] == "[M+Na]+"]
    assert len(sodium) == 1 and sodium[0][1] == "SODIUM" and sodium[0][5] == 6
    assert abs(sodium[0][4] - 1.0) < 1e-8
    print("routing: native edge reproduces baseline; shifted Na edge recovered exactly")

    base = ["A", "B", "C", "D", "E"] + [str(i) for i in range(20)]
    assert merged_rank(base, [], (2, 4, 6, 8, 10), "C") == 3
    assert merged_rank(base, ["X"], (2, 4, 6, 8, 10), "C") == 4
    assert merged_rank(base, ["X"], (2, 4, 6, 8, 10), "X") == 2
    assert merged_rank(base, ["X"], (2, 4, 6, 8, 10), "not-present") is None
    print("merge: insertion, displacement, and no-op arithmetic OK")


if __name__ == "__main__":
    main()
