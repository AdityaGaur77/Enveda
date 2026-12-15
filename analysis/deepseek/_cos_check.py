"""Equivalence check: vectorised calc_cosine (extprec) vs cell 27 calc_cosine, verbatim Python version."""
import sys, time
sys.path.insert(0, r"C:/Users/adity/Downloads/Enveda/analysis/deepseek")
import numpy as np
import extprec as E


def calc_cosine_ref(qm, qi, rm, ri, tol=0.015):
    """kaggle/a511-nist/casmi26-a511-nist.ipynb, cell 27, L390-414, verbatim."""
    if len(qm) == 0 or len(rm) == 0:
        return 0.0, 0
    qa, ra = np.sqrt(qi), np.sqrt(ri)
    qa = qa / (np.linalg.norm(qa) + 1e-12)
    ra = ra / (np.linalg.norm(ra) + 1e-12)
    j0 = np.searchsorted(rm, qm - tol, 'left')
    j1 = np.searchsorted(rm, qm + tol, 'right')
    pairs = [
        (qa[i] * ra[j], i, j)
        for i in range(len(qm))
        for j in range(j0[i], j1[i])
    ]
    if not pairs:
        return 0.0, 0
    pairs.sort(reverse=True)
    ui, uj, s, n = set(), set(), 0.0, 0
    for p, i, j in pairs:
        if i in ui or j in uj:
            continue
        ui.add(i)
        uj.add(j)
        s += p
        n += 1
    return float(s), n


def main():
    refs = E.load_extlib()
    rng = np.random.default_rng(1)
    n_ok, n_bad, maxd = 0, 0, 0.0
    t_vec = t_ref = 0.0
    for _ in range(300):
        k = int(rng.integers(0, len(refs["prec"])))
        pk = E.ref_peaks(refs, k, 0.0)
        if pk is None:
            continue
        rm, ri = pk
        # synthetic query: jitter the reference peaks and drop a few
        keep = rng.random(len(rm)) > 0.4
        qm = rm[keep] + rng.normal(0, 0.01, keep.sum())
        qi = ri[keep] * rng.uniform(0.5, 2.0, keep.sum())
        o = np.argsort(qm); qm, qi = qm[o], qi[o]
        t0 = time.perf_counter(); a = E.calc_cosine(qm, qi, rm, ri, True); t1 = time.perf_counter()
        b = calc_cosine_ref(qm, qi, rm, ri); t2 = time.perf_counter()
        t_vec += t1 - t0; t_ref += t2 - t1
        d = abs(a[0] - b[0])
        maxd = max(maxd, d)
        if abs(a[0] - b[0]) < 1e-12 and a[1] == b[1]:
            n_ok += 1
        else:
            n_bad += 1
            print("MISMATCH", a, b)
    print(f"matches {n_ok}, mismatches {n_bad}, max abs cos diff {maxd:.2e}")
    print(f"mean time vectorised {1e3*t_vec/300:.3f} ms, verbatim {1e3*t_ref/300:.3f} ms")


if __name__ == "__main__":
    main()
