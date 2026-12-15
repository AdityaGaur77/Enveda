"""AN-PAIR: pair features shared by the training build, the bench pool and the bench.

Everything here is computed from two spectra (query, library) plus their precursors.
No structure is touched, so the identical function serves
  * the training pairs  (both sides are library consensus spectra), and
  * the inference pairs (query consensus spectrum vs library consensus spectrum).

Feature list is fixed in FEATS; the model is trained on float32 rows in that order.
"""
import numpy as np

TOL = 0.0101
BIN_WIDTH = 50.0
N_BINS = 20
MAJOR_AMP = 0.25

FEATS = (
    "modcos", "ent", "nl", "jac",            # the four AN-RET measures
    "matches",                              # deployed modified-cosine match count
    "n_q", "n_l",                           # peak counts
    "frac_q_matched", "frac_l_matched",     # matched / own peaks
    "q_energy_shared", "l_energy_shared",   # fraction of L2 energy on matched peaks
    "cos_plain",                            # cosine without the precursor shift
    "cos_bin",                              # cosine of 50 Da intensity histograms
    "dprec", "abs_dprec", "rel_dprec",      # precursor difference (Da, |Da|, rel)
    "shifted",                              # |dprec| > 0.02 Da
    "top5_share",                           # share of matched product in the 5 best peaks
    "high_share",                           # matched product above 0.8 * precursor
    "mass_mean_rel", "mass_std_rel",        # matched peak m/z position, / precursor
    "n_major_q", "n_major_l",               # peaks with amp > 0.25
    "jac_loose",                            # 0.02 Da Jaccard on shifted peaks
    "cos_gap", "ent_gap",                   # modcos - cos_plain, ent - modcos
)


def _match_idx(a, b, tol=TOL):
    """Greedy one-to-one match of two ascending arrays, returned as index pairs."""
    i = j = 0
    na, nb = len(a), len(b)
    out = []
    while i < na and j < nb:
        d = a[i] - b[j]
        if d < -tol:
            i += 1
        elif d > tol:
            j += 1
        else:
            out.append((i, j))
            i += 1
            j += 1
    return out


def pair_features(qmz, qamp, qprec, lmz, lamp, lprec, modcos, matches):
    """Return the feature dict for one (query, library) pair."""
    qmz = np.asarray(qmz, np.float64)
    lmz = np.asarray(lmz, np.float64)
    qamp = np.asarray(qamp, np.float64)
    lamp = np.asarray(lamp, np.float64)
    shift = float(qprec) - float(lprec)

    pairs = _match_idx(qmz - shift, lmz)
    qi = np.asarray([p[0] for p in pairs], np.int64)
    li = np.asarray([p[1] for p in pairs], np.int64)
    nq, nlib = len(qmz), len(lmz)
    m = len(pairs)

    # energy fractions are exact on the L2-normalised sqrt-amplitudes
    q_e = qamp * qamp
    l_e = lamp * lamp
    prod = qamp[qi] * lamp[li] if m else np.zeros(0)

    plain = _match_idx(qmz, lmz)
    pqi = np.asarray([p[0] for p in plain], np.int64)
    pli = np.asarray([p[1] for p in plain], np.int64)

    loose = _match_idx(qmz - shift, lmz, tol=2 * TOL)

    qb = np.zeros(N_BINS)
    lb = np.zeros(N_BINS)
    np.add.at(qb, np.clip((qmz / BIN_WIDTH).astype(int), 0, N_BINS - 1), q_e)
    np.add.at(lb, np.clip((lmz / BIN_WIDTH).astype(int), 0, N_BINS - 1), l_e)
    den = float(np.sqrt((qb * qb).sum() * (lb * lb).sum()))

    if m:
        mm = qmz[qi] - shift
        top5 = np.sort(prod)[::-1][:5].sum()
        hi = mm >= 0.8 * float(qprec)
        d = dict(
            top5_share=float(top5 / prod.sum()) if prod.sum() > 0 else 0.0,
            high_share=float(prod[hi].sum() / prod.sum()) if prod.sum() > 0 else 0.0,
            mass_mean_rel=float(mm.mean() / qprec),
            mass_std_rel=float(mm.std() / qprec),
            q_energy_shared=float(q_e[qi].sum()),
            l_energy_shared=float(l_e[li].sum()),
        )
    else:
        d = dict(top5_share=0.0, high_share=0.0, mass_mean_rel=0.0, mass_std_rel=0.0,
                 q_energy_shared=0.0, l_energy_shared=0.0)

    cplain = float((qamp[pqi] * lamp[pli]).sum()) if len(plain) else 0.0
    d.update(
        modcos=float(modcos),
        ent=0.0,  # filled by finalize() (needs the entropy helper)
        nl=0.0,
        jac=0.0,
        matches=float(matches),
        n_q=float(nq),
        n_l=float(nlib),
        frac_q_matched=float(m / nq) if nq else 0.0,
        frac_l_matched=float(m / nlib) if nlib else 0.0,
        cos_plain=cplain,
        cos_bin=float((qb * lb).sum() / den) if den > 0 else 0.0,
        dprec=shift,
        abs_dprec=abs(shift),
        rel_dprec=abs(shift) / max(float(lprec), 1.0),
        shifted=float(abs(shift) > 0.02),
        n_major_q=float((qamp > MAJOR_AMP).sum()),
        n_major_l=float((lamp > MAJOR_AMP).sum()),
        jac_loose=float(len(loose) / max(nq + nlib - len(loose), 1)),
        cos_gap=float(modcos) - cplain,
        ent_gap=0.0,
    )
    return d


def finalize(f, ent, nl, jac):
    """Attach the three measures that need the AN-RET helpers and the derived gaps."""
    f["ent"] = float(ent)
    f["nl"] = float(nl)
    f["jac"] = float(jac)
    f["ent_gap"] = float(ent) - f["modcos"]
    return f


def to_vector(feat):
    missing = [c for c in FEATS if c not in feat]
    if missing:
        raise KeyError(f"missing pair features: {missing}")
    return np.asarray([feat[c] for c in FEATS], np.float32)
