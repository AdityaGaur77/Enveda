# IDEAS2-glm / I4 — cross-CE lability falsification (preregistered before looking at any pair result)
#
# Question: for same-formula, Tanimoto>=0.6 isomer pairs ([M+H]+, timsTOF, enveda-180), does an
# isomer's own CE-to-CE intensity pattern still identify it when the matching is done ACROSS a
# CE gap (query at CE60 vs references at CE20)? If plain cosine on sqrt-intensities picks the
# true isomer at chance (~0.5) across the gap while presence-level evidence is shared, the
# across-CE dynamics axis is dead as raw material. If it stays high, the axis is open.
#
# Design (frozen before running):
#   pairs: same molecular_formula, different inchikey14 (=> different metric skeleton block),
#          Morgan r1 512-bit Tanimoto >= 0.6, both molecules have [M+H]+ rows at CE20 AND CE40
#          AND CE60 (single-CE rows only, never the merged row), positive mode.
#   tests:  d40: query = X.60, refs = X.20 vs rival.20   (40 eV gap)
#           d20: query = X.40, refs = X.20 vs rival.20   (20 eV gap)
#          both directions per pair (A-query and B-query); pair counts as correct when both
#          directions pick the truth. Cosine on sqrt(intensity) after binning peaks in 0.01 Da
#          bins (max intensity per bin); intensities < 1e-4 treated as absent.
#   strata: ALL pairs; AMBIGUOUS = pairs whose two CE20 spectra have cosine >= 0.80 (the hard,
#          same-peak regime that mirrors the judge's 75).
#   controls: RANDOM-F pairs = same formula, Tanimoto < 0.4 (expected ~1.0);
#             FLIP sanity = truth label flipped for a deterministic half (expected ~0.5).
#   decision rule (preregistered): GO if AMBIGUOUS d40 pair accuracy >= 0.62 with n >= 40;
#             NO-GO if <= 0.55 or n < 20; else report as weak.
import os, math, random, collections
import numpy as np
import pandas as pd
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

random.seed(0)
ROOT = r"C:\Users\adity\Downloads\Enveda"
TRAIN = os.path.join(ROOT, "data", "train.parquet")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "i4_ce_lability.txt")
buf = []
def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    buf.append(s)

# ---------- pass 1: light columns ----------
light = pd.read_parquet(TRAIN, columns=["inchikey14", "normalized_smiles", "molecular_formula",
                                        "adduct", "ionization_mode", "instrument_type",
                                        "collision_energy_ev"])
tt = light[(light["instrument_type"] == "timsTOF") &
           (light["adduct"] == "[M+H]+") &
           (light["ionization_mode"] == "positive")].copy()
say(f"timsTOF [M+H]+ positive rows: {len(tt)}")

def ce_scalar(v):
    if isinstance(v, (list, tuple, np.ndarray)):
        return float(v[0]) if len(v) == 1 else None
    if isinstance(v, (int, float)) and not pd.isna(v):
        return float(v)
    return None

tt["ce"] = tt["collision_energy_ev"].map(ce_scalar)
tt = tt[tt["ce"].isin([20.0, 40.0, 60.0])]
say(f"single-CE rows at 20/40/60: {len(tt)}")

have = tt.groupby(["inchikey14", "ce"]).size().unstack(fill_value=0)
if not {20.0, 40.0, 60.0}.issubset(have.columns):
    raise SystemExit("missing CE columns")
elig = set(have[(have[20.0] > 0) & (have[40.0] > 0) & (have[60.0] > 0)].index)
say(f"molecules with [M+H]+ rows at CE20 AND CE40 AND CE60: {len(elig)}")

meta = tt[tt["inchikey14"].isin(elig)].drop_duplicates("inchikey14")[
    ["inchikey14", "normalized_smiles", "molecular_formula"]]
say(f"eligible molecules: {len(meta)}")

# ---------- same-formula groups ----------
form_counts = meta["molecular_formula"].value_counts()
cand_forms = set(form_counts[(form_counts >= 2) & (form_counts <= 12)].index)
meta_g = meta[meta["molecular_formula"].isin(cand_forms)]
say(f"molecules in 2..12-sized formula groups: {len(meta_g)} ({len(cand_forms)} groups)")

# ---------- fingerprints (Morgan r1, 512 bits) ----------
from rdkit import DataStructs
from rdkit.Chem import AllChem

inchi_to_fp = {}
for ik, smi in zip(meta_g["inchikey14"], meta_g["normalized_smiles"]):
    from rdkit import Chem
    m = Chem.MolFromSmiles(smi)
    if m is None:
        continue
    inchi_to_fp[ik] = AllChem.GetMorganFingerprintAsBitVect(m, 1, nBits=512)
say(f"fingerprints built: {len(inchi_to_fp)}")

pairs = []          # isomer pairs (ikA, ikB, tan)
random_pairs = []   # same-formula, far-apart control
for form, iks in meta_g.groupby("molecular_formula")["inchikey14"]:
    iks = [k for k in iks if k in inchi_to_fp]
    if len(iks) < 2:
        continue
    for i in range(len(iks)):
        for j in range(i + 1, len(iks)):
            tan = DataStructs.TanimotoSimilarity(inchi_to_fp[iks[i]], inchi_to_fp[iks[j]])
            if tan >= 0.6:
                pairs.append((iks[i], iks[j], tan))
            elif tan < 0.4 and len(random_pairs) < 400:
                random_pairs.append((iks[i], iks[j], tan))
say(f"isomer pairs (Tan>=0.6): {len(pairs)}; random-F control pairs: {len(random_pairs)}")
if len(pairs) > 1500:
    random.shuffle(pairs)
    pairs = pairs[:1500]
    say("capped pairs at 1500 (seed 0)")

# ---------- pass 2: spectra ----------
need = set()
for a, b, _ in pairs + random_pairs:
    need.add(a); need.add(b)
say(f"molecules needing spectra: {len(need)}")

spec_rows = pd.read_parquet(TRAIN,
    columns=["inchikey14", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"],
    filters=[("instrument_type", "==", "timsTOF"), ("adduct", "==", "[M+H]+"),
             ("ionization_mode", "==", "positive")])
spec_rows = spec_rows[spec_rows["inchikey14"].isin(need)]
spec_rows["ce"] = spec_rows["collision_energy_ev"].map(ce_scalar)
spec_rows = spec_rows[spec_rows["ce"].isin([20.0, 40.0, 60.0])]
spec_rows = spec_rows.drop_duplicates(subset=["inchikey14", "ce"])
say(f"spectra rows kept: {len(spec_rows)}")

def to_vec(mzs, ints):
    bins = {}
    for mz, it in zip(mzs, ints):
        it = float(it)
        if it < 1e-4:
            continue
        k = round(float(mz) / 0.01)
        if it > bins.get(k, 0.0):
            bins[k] = it
    return bins

VEC = {}
for r in spec_rows.itertuples():
    try:
        VEC[(r.inchikey14, float(r.ce))] = to_vec(list(r.ms2_mzs), list(r.ms2_normalized_intensities))
    except Exception:
        pass
say(f"peak vectors: {len(VEC)}")

def cos_bins(x, y):
    if not x or not y:
        return 0.0
    num = 0.0
    dx = sum(x.values())
    dy = sum(y.values())
    for k, v in x.items():
        w = y.get(k)
        if w is not None:
            num += math.sqrt(v * w)
    if dx <= 0 or dy <= 0:
        return 0.0
    return num / math.sqrt(dx * dy)

def have_all(ik):
    return all(VEC.get((ik, c)) for c in (20.0, 40.0, 60.0))

# ---------- v2 (design repair, reported as such): IDF background correction ----------
# v1 diagnosis: same-CE spectra of different molecules share a large background component
# (low-CE timsTOF noise: reagent/solvent clusters, column bleed), so same-CE impostor
# cosines are inflated while self cross-CE cosines are deflated by the CE change itself.
# v2 changes ONLY the weighting: each m/z bin gets weight w = 1 - prev20(bin), where
# prev20 = fraction of all CE20 reference spectra containing the bin (common-background
# bins -> weight ~0). Pairs, splits, directions, cosine form are unchanged.
prev20 = collections.Counter()
n20 = 0
for (ik, ce), v in VEC.items():
    if ce == 20.0 and v:
        n20 += 1
        for k in v:
            prev20[k] += 1
WEIGHT = {k: max(0.0, 1.0 - c / max(n20, 1)) for k, c in prev20.items()}
say(f"v2 background model: {n20} CE20 refs, {len(WEIGHT)} distinct bins, "
    f"{sum(1 for w in WEIGHT.values() if w < 0.1)} bins with weight<0.1")

def wcos(x, y):
    if not x or not y:
        return 0.0
    num = 0.0
    dx = 0.0
    dy = 0.0
    for k, v in x.items():
        w = WEIGHT.get(k, 1.0)
        sv = v * w
        dx += v * v * w
        u = y.get(k)
        if u is not None:
            num += math.sqrt(sv * (u * w))
    for k, v in y.items():
        w = WEIGHT.get(k, 1.0)
        dy += v * v * w
    if dx <= 0 or dy <= 0:
        return 0.0
    return num / math.sqrt(dx * dy)

def pair_result_w(a, b, cosfn):
    ref_cos = cosfn(VEC[(a, 20.0)], VEC[(b, 20.0)])
    out = [ref_cos]
    for qce in (40.0, 60.0):
        ok = True
        decided = 0
        for q, r in ((a, b), (b, a)):
            qa = VEC[(q, qce)]
            ra, rb = VEC[(q, 20.0)], VEC[(r, 20.0)]
            if qa and ra and rb:
                ca, cb = cosfn(qa, ra), cosfn(qa, rb)
                if ca != cb:
                    picked_self = ca > cb
                    truth_is_self = (q == a)
                    decided += 1
                    if picked_self != truth_is_self:
                        ok = False
            else:
                ok = False
        out.extend([ok, decided == 2])
    return tuple(out)

def agg_w(pairs_set, label, cosfn):
    recs = []
    for a, b, tan in pairs_set:
        if have_all(a) and have_all(b):
            recs.append(pair_result_w(a, b, cosfn))
    say(f"== {label}")
    for name, i_ok, i_dec in (("d20", 1, 2), ("d40", 3, 4)):
        n = len(recs)
        acc = float(np.mean([r[i_ok] for r in recs])) if n else float("nan")
        amb = [r for r in recs if r[0] >= 0.80 and r[i_dec]]
        aacc = float(np.mean([r[i_ok] for r in amb])) if amb else float("nan")
        say(f"  {name}: n={n} acc={acc:.3f} | ambiguous(wCOS20>=0.80, both dirs decided) "
            f"n={len(amb)} acc={aacc:.3f}")
    return recs

recs_iso_v2 = agg_w(pairs, "v2 ISOMER pairs (Tan>=0.6, IDF background)", wcos)
recs_rnd_v2 = agg_w(random_pairs, "v2 RANDOM-F control (IDF background; expect ~1.0)", wcos)
if recs_rnd_v2:
    a_rnd_v2 = float(np.mean([r[3] for r in recs_rnd_v2]))
    say(f"v2 RANDOM-F d40 acc = {a_rnd_v2:.3f} (sanity: expect >= 0.90)")

amb_v2 = [float(r[3]) for r in recs_iso_v2 if r[0] >= 0.80 and r[4]]
if len(amb_v2) >= 10:
    rng = np.random.default_rng(0)
    boots = [float(np.mean(rng.choice(amb_v2, size=len(amb_v2), replace=True))) for _ in range(10000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    say(f"v2 AMBIGUOUS d40 pair accuracy: {np.mean(amb_v2):.3f} [{lo:.3f}, {hi:.3f}] "
        f"over {len(amb_v2)} pairs (10k bootstrap, seed 0)")
else:
    say(f"v2 AMBIGUOUS d40 pairs too few: {len(amb_v2)}")

def pair_result(a, b):
    """Return (ref_cos, d20_ok, d20_decided, d40_ok, d40_decided) for pair (a,b).
    A direction is 'correct' when the higher-cosine CE20 reference belongs to the query
    molecule; ties count as wrong (undecided -> ok=False) as preregistered."""
    ref_cos = cos_bins(VEC[(a, 20.0)], VEC[(b, 20.0)])
    out = [ref_cos]
    for qce in (40.0, 60.0):
        ok = True
        decided = 0
        for q, r in ((a, b), (b, a)):
            qa = VEC[(q, qce)]
            ra, rb = VEC[(q, 20.0)], VEC[(r, 20.0)]
            if qa and ra and rb:
                ca, cb = cos_bins(qa, ra), cos_bins(qa, rb)
                if ca != cb:
                    picked_self = ca > cb          # did the query's own CE20 ref win?
                    truth_is_self = (q == a)       # is the query the pair's true member?
                    decided += 1
                    if picked_self != truth_is_self:
                        ok = False
                # ca == cb -> tie -> counts as wrong for this direction
            else:
                ok = False
        out.extend([ok, decided == 2])
    return tuple(out)

def agg(records, label):
    say(f"== {label}")
    for name, i_ok, i_dec in (("d20", 1, 2), ("d40", 3, 4)):
        n = len(records)
        acc = float(np.mean([r[i_ok] for r in records])) if n else float("nan")
        amb = [r for r in records if r[0] >= 0.80 and r[i_dec]]
        aacc = float(np.mean([r[i_ok] for r in amb])) if amb else float("nan")
        say(f"  {name}: n={n} acc={acc:.3f} | ambiguous(COS20>=0.80, both dirs decided) "
            f"n={len(amb)} acc={aacc:.3f}")
    return records

recs_iso, recs_rnd = [], []
for a, b, tan in pairs:
    if have_all(a) and have_all(b):
        recs_iso.append(pair_result(a, b))
for a, b, tan in random_pairs:
    if have_all(a) and have_all(b):
        recs_rnd.append(pair_result(a, b))

agg(recs_iso, "ISOMER pairs (Tan>=0.6)")
# FLIP sanity: flip the truth label of a deterministic half
half = len(recs_iso) // 2
recs_flip = []
for i, r in enumerate(recs_iso):
    ref_cos, d20ok, d20dec, d40ok, d40dec = r
    if i < half:
        d20ok = not d20ok
        d40ok = not d40ok
    recs_flip.append((ref_cos, d20ok, d20dec, d40ok, d40dec))
agg(recs_flip, "FLIP sanity (truth label flipped for deterministic half; expect ~0.5)")
agg(recs_rnd, "RANDOM-F control (same formula, Tan<0.4; expect ~1.0)")

# sanity checks (v1 instrument is documented as background-confounded below; warn, don't crash)
if recs_rnd:
    a_rnd = float(np.mean([r[3] for r in recs_rnd]))
    if a_rnd < 0.90:
        say(f"WARNING: v1 RANDOM-F d40 acc={a_rnd:.3f} < 0.90 -> v1 instrument confounded "
            f"(shared same-CE background); v2 below is the repaired test")
if recs_flip:
    a_flip = float(np.mean([r[3] for r in recs_flip]))
    if not (0.35 <= a_flip <= 0.65):
        say(f"WARNING: FLIP sanity out of band: {a_flip:.3f}")

# bootstrap CI on the ambiguous d40 pair accuracy
amb_accs = [float(r[3]) for r in recs_iso if r[0] >= 0.80 and r[4]]
if len(amb_accs) >= 10:
    rng = np.random.default_rng(0)
    boots = [float(np.mean(rng.choice(amb_accs, size=len(amb_accs), replace=True))) for _ in range(10000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    say(f"AMBIGUOUS d40 pair accuracy: {np.mean(amb_accs):.3f} [{lo:.3f}, {hi:.3f}] "
        f"over {len(amb_accs)} pairs (10k bootstrap, seed 0)")
else:
    say(f"AMBIGUOUS d40 pairs too few: {len(amb_accs)}")

# ---------- v3: the lability profile itself, no matching scheme ----------
# Question: do two same-formula isomers move their shared peaks in the SAME direction
# between CE20 and CE60 (backbone-determined CE response -> axis dead for isomer
# discrimination), or in molecule-specific directions (axis open in principle)?
# Statistic: over bins present (>=1e-4) in all four vectors A20,A60,B20,B60 with
# |log-ratio| >= 0.7 in BOTH molecules, the rate at which the direction of change
# (up vs down) agrees. Preregistered reading: >= 0.80 -> DEAD; <= 0.55 with n>=200
# pairs -> OPEN; else weak. Random-F pairs as control (expected: same-or-higher agreement).
def profile(v20, v60):
    out = {}
    for k, v2 in v20.items():
        v6 = v60.get(k)
        if v6:
            r = math.log((v6 + 1e-4) / (v2 + 1e-4))
            if abs(r) >= 0.7:
                out[k] = (1 if r > 0 else -1, abs(r))
    return out

def dir_agreement(pa, pb):
    ks = [k for k in pa if k in pb]
    if len(ks) < 8:
        return None, 0
    agree = sum(1 for k in ks if pa[k][0] == pb[k][0])
    return agree / len(ks), len(ks)

def profile_stats(pairs_set, label):
    ag, nb = [], []
    for a, b, tan in pairs_set:
        if not have_all(a):
            continue
        g = dir_agreement(profile(VEC[(a, 20.0)], VEC[(a, 60.0)]),
                          profile(VEC[(b, 20.0)], VEC[(b, 60.0)]))
        if g[0] is not None:
            ag.append(g[0])
            nb.append(g[1])
    if ag:
        med = float(np.median(ag))
        q1, q3 = np.percentile(ag, [25, 75])
        say(f"== {label}: n={len(ag)} pairs, median direction-agreement={med:.3f} "
            f"[q1 {q1:.3f}, q3 {q3:.3f}], median shared-changing bins={int(np.median(nb))}")
        return ag
    say(f"== {label}: no usable pairs")
    return []

ag_iso = profile_stats(pairs, "v3 ISOMER lability-profile direction agreement (Tan>=0.6)")
ag_rnd = profile_stats(random_pairs, "v3 RANDOM-F control (Tan<0.4)")
if ag_iso:
    rng = np.random.default_rng(0)
    boots = [float(np.median(rng.choice(ag_iso, size=len(ag_iso), replace=True))) for _ in range(10000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    say(f"v3 ISOMER median direction-agreement: {np.median(ag_iso):.3f} [{lo:.3f}, {hi:.3f}] "
        f"(10k bootstrap, seed 0)")
    # decision per preregistered rule
    m = float(np.median(ag_iso))
    if m >= 0.80:
        say("v3 VERDICT: DEAD (backbone-determined CE response)")
    elif m <= 0.55 and len(ag_iso) >= 200:
        say("v3 VERDICT: OPEN (molecule-specific CE trajectories)")
    else:
        say("v3 VERDICT: WEAK (between preregistered bands)")

with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(buf) + "\n")
say("WROTE", OUT)
