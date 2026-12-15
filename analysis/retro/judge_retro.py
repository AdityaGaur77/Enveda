"""Which judge predicted the PRIVATE score: the public board or our offline benches?

Pairs = (test, its base), both scored on our account (docs/submissions.csv row indexes).
Offline = the verdict our offline bench gave BEFORE the board (source in the comment).
Run from the repo root: python analysis/retro/judge_retro.py  -> prints a markdown report.
"""
import csv, statistics as st

R = list(csv.DictReader(open("docs/submissions.csv", encoding="utf8")))
N_PUB, N_PRIV = 125, 275
FP, FV = 1 / N_PUB, 1 / N_PRIV          # one rank-1 flip on each board

# test -> base (row indexes). Composite or uncertain bases are left out.
PAIRS = {}
def add(base, *tests):
    for t in tests: PAIRS[t] = base
add(1, 2, 3, 4, 5, 6)                      # v29 fork knobs
add(12, 11, 13, 14)                        # v34 base, knobs
add(10, 15, 16, 17, 18, 19)                # v45 vs v44
add(16, 20, 21, 22, 23, 24, 25, 26, 28)    # v46/v47 on ice0
add(25, 31, 32, 33, 34, 35, 36, 37, 38, 39)
add(35, 40, 41, 42, 43, 44)
add(42, 45, 46, 47, 48, 49)
add(48, 50, 51, 52, 53, 54)
add(50, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64)
add(64, 65, 66, 67, 68, 69)
add(69, 70, 71, 72, 73, 74, 93)            # 93 = switch to the copied public p464
add(93, 94, 95, 98, 99)
add(95, 96, 97)
add(100, 101, 103)
add(105, 104, 106, 107, 108, 109, 110, 111)
add(112, 113)
add(114, 115, 116, 117, 118)
add(131, 133, 135)
add(137, 138, 139, 140)
add(141, 142)
add(144, 143, 145, 146, 147)
add(148, 150, 151, 153, 154, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169)
add(170, 171, 172, 173, 174, 176, 177, 178, 179, 180, 181, 182)
add(184, 185, 186, 187)
add(189, 191)
add(190, 192, 193, 194, 195, 197)
add(198, 199, 201, 202, 203, 205, 206, 207, 208, 209, 210, 211, 212, 215)
add(215, 218, 219, 220, 221)
add(220, 222, 223, 224, 225, 226, 229, 230, 231)

# Offline verdict before the board: +1 GO, -1 NO-GO.
OFFLINE = {
    103: (+1, "ftA GLACIER: 3000-mol bench top-1 0.669->0.707, NP bench p=0.01"),
    110: (+1, "ftA GLACIER (same)"),
    113: (+1, "ftA GLACIER (same)"),
    111: (+1, "control scorer: bench_np top-1 0.206 vs 0.143"),
    133: (+1, "FRIGID de novo: offline top-1 timsTOF 48%"),
    135: (+1, "fine-tuned MIST: offline timsTOF +0.044"),
    158: (+1, "graft family: offline net +0.08"), 159: (+1, "graft + consensus: offline net +0.08"),
    161: (+1, "graft family"), 162: (+1, "graft family"), 164: (+1, "graft family"),
    186: (+1, "lam0585: leak-free bench GO"), 187: (+1, "lam0510: leak-free bench GO"),
    192: (-1, "popularity promotion: an_popiso NO-GO on the clean bench (board probe anyway)"),
    201: (+1, "skip negative-only lists: subq bench GO"),
    203: (+1, "deep PubChem rescoring: R8/R10 +0.04..0.10"), 205: (+1, "deep rescoring on VT tier: R10 family"),
    215: (+1, "rank-2 swap on weak lists: r13_fx anatomy + bench"),
    219: (+1, "V11-TNP fine-tune: bench +0.022, CI90 +0.007..+0.038"),
    223: (+1, "V10-ratio guard: r5 bench"), 224: (+1, "V10-ratio guard: r5 bench"), 226: (+1, "V10-ratio guard: r5 bench"),
    229: (+1, "ring-closure swap: t16_newd GO"), 230: (+1, "ring-closure swap v2: t16_newd GO"),
    231: (+1, "deep 4/4 challenger: t16_newa MAYBE"),
}


def f(i, k): return float(R[i][k])


def sign(x, tie):  # tie band in score units
    return 0 if abs(x) < tie else (1 if x > 0 else -1)


rows = []
for t, b in PAIRS.items():
    if not (R[t]["public"] and R[b]["public"]) or f(t, "public") < 0.3:   # skip broken runs and rank probes
        continue
    dp, dv = f(t, "public") - f(b, "public"), f(t, "private") - f(b, "private")
    rows.append(dict(t=t, b=b, dp=dp, dv=dv, fp=dp / FP, fv=dv / FV, off=OFFLINE.get(t)))

out = []
P = out.append
P("# Which judge predicted the private score?\n")
P(f"{len(rows)} paired tests on our account: a test and its base, both scored. "
  f"A flip = one molecule entering or leaving rank 1: {FP:.4f} public, {FV:.4f} private.\n")

# 1. Public board as judge
corr = st.correlation([r["dp"] for r in rows], [r["dv"] for r in rows])
P(f"## 1. The public board as the judge\n\nCorrelation of public change vs private change over all pairs: **{corr:.2f}**.\n")
P("| Public move | Pairs | Private went the same way | Private went the other way | Private tie (< 1 flip) |")
P("|---|---|---|---|---|")
for lo, hi, name in ((0, 2, "< 2 flips (TIE band)"), (2, 3, "2-3 flips (WEAK)"), (3, 99, ">= 3 flips (SIGNAL)")):
    g = [r for r in rows if lo <= abs(r["fp"]) < hi]
    nz = [r for r in g if abs(r["fp"]) > 0]
    same = sum(1 for r in nz if sign(r["dv"], FV) == (1 if r["dp"] > 0 else -1))
    opp = sum(1 for r in nz if sign(r["dv"], FV) == (-1 if r["dp"] > 0 else 1))
    P(f"| {name} | {len(g)} | {same} | {opp} | {len(g) - same - opp} |")
zero = [r for r in rows if r["dp"] == 0]
P(f"\nPublic ties at exactly 0.000: {len(zero)} pairs. Their private change ranged "
  f"{min(r['dv'] for r in zero):+.3f} to {max(r['dv'] for r in zero):+.3f} "
  f"({sum(1 for r in zero if abs(r['dv']) >= FV)} of them moved 1+ private flip).\n")

# 2. Offline benches as judge
P("## 2. Our offline benches as the judge\n")
P("| Test | Offline said | Public change | Private change | Who was right on private |")
P("|---|---|---|---|---|")
score = {"offline": 0, "public": 0, "n": 0}
for r in sorted((r for r in rows if r["off"]), key=lambda r: r["t"]):
    v, why = r["off"]
    ps = sign(r["dv"], FV)
    pub = sign(r["dp"], 2 * FP)                       # what the public board, read with a 2-flip tie band, said
    off_ok = ps == v or (v == -1 and ps <= 0)
    pub_ok = pub == ps
    score["n"] += 1; score["offline"] += off_ok; score["public"] += pub_ok
    who = "both" if off_ok and pub_ok else "offline" if off_ok else "public" if pub_ok else "neither"
    name = R[r["t"]]["description"].split(":")[0][:28] or f"row {r['t']}"
    P(f"| {name} | {'GO' if v > 0 else 'NO-GO'}: {why} | {r['dp']:+.3f} | {r['dv']:+.3f} | {who} |")
P(f"\nOn these {score['n']} tests, the offline verdict matched the private direction {score['offline']} times; "
  f"the public board (2-flip tie band) matched it {score['public']} times. "
  "'Matched' for a GO means private went up by 1+ flip; for a NO-GO it means private did not go up.\n")
go = [r for r in rows if r["off"] and r["off"][0] > 0]
P(f"Mean private change of offline GO tests: **{st.mean(r['dv'] for r in go):+.4f}** "
  f"(n={len(go)}); mean public change of the same tests: {st.mean(r['dp'] for r in go):+.4f}.\n")
print("\n".join(out))
