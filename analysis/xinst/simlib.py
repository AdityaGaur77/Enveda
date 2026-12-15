"""Shared numba kernels for the cross-instrument study (greedy cosine / entropy, peak weights, match masks)."""
import numpy as np
from numba import njit, prange

TOL = 0.01
# reliability bins: m/z ratio (10) x relative intensity (5) x neutral-loss band (6)
NRB, NIB, NLB = 10, 5, 6
NBIN = NRB * NIB * NLB


@njit(cache=True)
def peak_bin(mz, it, prec):
    r = min(int(mz / prec * NRB), NRB - 1) if prec > 0 else 0
    if it >= 0.5:
        ib = 0
    elif it >= 0.2:
        ib = 1
    elif it >= 0.05:
        ib = 2
    elif it >= 0.01:
        ib = 3
    else:
        ib = 4
    L = prec - mz
    if L < 1.0:
        lb = 0
    elif L < 20:
        lb = 1
    elif L < 50:
        lb = 2
    elif L < 100:
        lb = 3
    elif L < 200:
        lb = 4
    else:
        lb = 5
    return (r * NIB + ib) * NLB + lb


@njit(cache=True, parallel=True)
def make_weights(off, mz, it, prec, side, b, a, noprec, mult, use_mult):
    """w = it^b * mz^a (* mult[side, bin]), zero for peaks above prec-1.5 if noprec; L2-normalised per spectrum."""
    n = len(off) - 1
    w = np.zeros(len(mz), np.float32)
    for i in prange(n):
        s = 0.0
        for k in range(off[i], off[i + 1]):
            if noprec and mz[k] > prec[i] - 1.5:
                continue
            v = it[k] ** b
            if a != 0.0:
                v *= mz[k] ** a
            if use_mult:
                v *= mult[side[i], peak_bin(mz[k], it[k], prec[i])]
            w[k] = v; s += v * v
        if s > 0:
            s = np.sqrt(s)
            for k in range(off[i], off[i + 1]):
                w[k] /= s
    return w


@njit(cache=True, parallel=True)
def ent_weights(off, it):
    n = len(off) - 1
    e = np.zeros(len(it), np.float32)
    for i in prange(n):
        a, b = off[i], off[i + 1]
        if b == a:
            continue
        tot = 0.0
        for k in range(a, b):
            tot += it[k]
        S = 0.0
        for k in range(a, b):
            p = it[k] / tot
            if p > 0:
                S -= p * np.log(p)
        wexp = 1.0
        if S < 3.0:
            wexp = 0.25 + S * 0.25
        t2 = 0.0
        for k in range(a, b):
            t2 += (it[k] / tot) ** wexp
        for k in range(a, b):
            e[k] = (it[k] / tot) ** wexp / t2
    return e


@njit(cache=True)
def one_pair(qmz, qw, qe, cmz, cw, ce, tol, shift):
    """greedy one-to-one matching by cos-weight product; shift != 0 -> modified cosine (also m/z - shift)."""
    n1 = len(qmz); n2 = len(cmz)
    cap = n1 * 16
    ia = np.empty(cap, np.int64); ja = np.empty(cap, np.int64); sa = np.empty(cap, np.float64)
    m = 0
    j0 = 0
    for i in range(n1):
        if qw[i] <= 0:
            continue
        while j0 < n2 and cmz[j0] < qmz[i] - tol:
            j0 += 1
        j = j0
        while j < n2 and cmz[j] <= qmz[i] + tol and m < cap:
            if cw[j] > 0:
                ia[m] = i; ja[m] = j; sa[m] = qw[i] * cw[j]; m += 1
            j += 1
    if shift != 0.0:
        j0 = 0
        for i in range(n1):
            if qw[i] <= 0:
                continue
            t = qmz[i] - shift
            while j0 < n2 and cmz[j0] < t - tol:
                j0 += 1
            j = j0
            while j < n2 and cmz[j] <= t + tol and m < cap:
                if cw[j] > 0:
                    ia[m] = i; ja[m] = j; sa[m] = qw[i] * cw[j]; m += 1
                j += 1
    if m == 0:
        return 0.0, 0.0, 0
    o = np.argsort(-sa[:m])
    ui = np.zeros(n1, np.bool_); uj = np.zeros(n2, np.bool_)
    cos = 0.0; nm = 0
    D = np.log(2.0) * 2.0
    for t in o:
        i = ia[t]; j = ja[t]
        if ui[i] or uj[j]:
            continue
        ui[i] = True; uj[j] = True
        cos += sa[t]; nm += 1
        a = np.float64(qe[i]); b = np.float64(ce[j])
        if a > 0 and b > 0:
            D -= (a + b) * np.log(2.0)
            D += a * np.log(a) + b * np.log(b) - (a + b) * np.log((a + b) / 2.0)
    return cos, 1.0 - D / np.log(4.0), nm


@njit(cache=True, parallel=True)
def score_pairs(qi, ci, off, mz, w, e, tol, prec, modified):
    n = len(qi)
    cos = np.zeros(n, np.float32); ent = np.zeros(n, np.float32); nm = np.zeros(n, np.int16)
    for t in prange(n):
        a, b = off[qi[t]], off[qi[t] + 1]
        u, v = off[ci[t]], off[ci[t] + 1]
        sh = prec[qi[t]] - prec[ci[t]] if modified else 0.0
        if abs(sh) < 2 * tol:
            sh = 0.0
        c_, e_, n_ = one_pair(mz[a:b], w[a:b], e[a:b], mz[u:v], w[u:v], e[u:v], tol, sh)
        cos[t] = c_; ent[t] = e_; nm[t] = n_
    return cos, ent, nm


@njit(cache=True)
def match_mask(qmz, qw, cmz, cw, tol):
    n1 = len(qmz); n2 = len(cmz)
    cap = n1 * 16
    ia = np.empty(cap, np.int64); ja = np.empty(cap, np.int64); sa = np.empty(cap, np.float64)
    m = 0; j0 = 0
    for i in range(n1):
        if qw[i] <= 0:
            continue
        while j0 < n2 and cmz[j0] < qmz[i] - tol:
            j0 += 1
        j = j0
        while j < n2 and cmz[j] <= qmz[i] + tol and m < cap:
            if cw[j] > 0:
                ia[m] = i; ja[m] = j; sa[m] = qw[i] * cw[j]; m += 1
            j += 1
    ui = np.zeros(n1, np.bool_); uj = np.zeros(n2, np.bool_)
    if m:
        o = np.argsort(-sa[:m])
        for t in o:
            i = ia[t]; j = ja[t]
            if ui[i] or uj[j]:
                continue
            ui[i] = True; uj[j] = True
    return ui, uj


@njit(cache=True)
def bin_counts(pairs_q, pairs_c, off, mz, it, prec, w, tol, side, cnt, hit):
    """accumulate per-side, per-bin peak counts and matched counts over the given pairs."""
    for t in range(len(pairs_q)):
        q = pairs_q[t]; c = pairs_c[t]
        a, b = off[q], off[q + 1]; u, v = off[c], off[c + 1]
        ui, uj = match_mask(mz[a:b], w[a:b], mz[u:v], w[u:v], tol)
        for k in range(a, b):
            if w[k] <= 0:
                continue
            bb = peak_bin(mz[k], it[k], prec[q])
            cnt[side[q], bb] += 1
            if ui[k - a]:
                hit[side[q], bb] += 1
        for k in range(u, v):
            if w[k] <= 0:
                continue
            bb = peak_bin(mz[k], it[k], prec[c])
            cnt[side[c], bb] += 1
            if uj[k - u]:
                hit[side[c], bb] += 1
