# AN_LBMAP — step 2: molecule metadata + list loading + pairwise diffs
# Inputs read-only: data/test.parquet, branch_p540/kout_rrk/frozen_candidate_evidence.parquet,
#   work/validation_intel/visible_test_truth.parquet (if present), the real 400-row submission csvs.
# Outputs: analysis/deepseek/work/lbmap_meta.json, lbmap_pairs.json, lbmap_diffs.csv
import json, os, hashlib, itertools
import pandas as pd

ROOT = r"C:\Users\adity\Downloads\Enveda"
W = os.path.join(ROOT, "analysis", "deepseek", "work")

# ---------- metadata ----------
t = pd.read_parquet(os.path.join(ROOT, "data", "test.parquet"))
print("test.parquet", t.shape, t.columns.tolist())

meta = {}
for mid, g in t.groupby("molecule_id"):
    modes = set(g["ionization_mode"].astype(str))
    meta[mid] = {
        "n_spec": int(len(g)),
        "pos_only": bool(modes <= {"positive"}),
        "adducts": sorted(set(g["adduct"].astype(str))) if "adduct" in g.columns else [],
        "mz_min": float(g["precursor_mz"].min()) if "precursor_mz" in g.columns else None,
        "mz_max": float(g["precursor_mz"].max()) if "precursor_mz" in g.columns else None,
    }
mids = sorted(meta)
print("mids", len(mids), "pos_only", sum(1 for m in mids if meta[m]["pos_only"]))

ev = pd.read_parquet(os.path.join(ROOT, "branch_p540", "kout_rrk", "frozen_candidate_evidence.parquet"))
print("evidence", ev.shape, ev.columns.tolist()[:20])
libcol = None
for c in ("library_max", "lib_max", "max_library_cos"):
    if c in ev.columns:
        libcol = c
        break
if libcol is None:
    print("no library_max column; candidates:", [c for c in ev.columns if "lib" in c.lower()])
    libcol = [c for c in ev.columns if "lib" in c.lower()][0]
idcol = "molecule_id" if "molecule_id" in ev.columns else ev.columns[0]
libmax = ev.groupby(idcol)[libcol].max().to_dict()

# exact mass from the decoy annotation (same formula as truth)
vt_path = os.path.join(ROOT, "work", "validation_intel", "visible_test_truth.parquet")
mass = {}
if os.path.exists(vt_path):
    vt = pd.read_parquet(vt_path)
    print("visible_test_truth", vt.shape, vt.columns.tolist())
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors
        smi_col = [c for c in vt.columns if "smiles" in c.lower()][0]
        smi = vt.groupby("molecule_id")[smi_col].first()
        for mid, s in smi.items():
            m = Chem.MolFromSmiles(s)
            if m is not None:
                mass[mid] = Descriptors.MolWt(m)
    except Exception as ex:
        print("rdkit mass failed:", ex)
else:
    print("no visible_test_truth.parquet; mass bins skipped")

def mass_bin(m):
    if m is None:
        return "?"
    if m < 300: return "<300"
    if m < 400: return "300-400"
    if m < 500: return "400-500"
    if m < 600: return "500-600"
    if m < 800: return "600-800"
    return ">800"

for mid in mids:
    meta[mid]["lib_max"] = float(libmax.get(mid, float("nan")))
    meta[mid]["weak"] = bool(meta[mid]["lib_max"] < 0.825 and meta[mid]["pos_only"])
    meta[mid]["mass"] = mass.get(mid)
    meta[mid]["mass_bin"] = mass_bin(mass.get(mid))
    meta[mid]["adduct_class"] = "+H" if any("[M+H]" in a for a in meta[mid]["adducts"]) else ("-H" if any("[M-H]" in a for a in meta[mid]["adducts"]) else "other")

# ---------- lists ----------
REAL = {  # path -> (label, score or None, provenance note)
    r"work\klogs\casmi26-nn480-v2np\submission.csv": ("nn480-v2np", 0.481, "ours 58122870 2026-11-08, klog download of scored version"),
    r"kaggle\nn480-ctrl\out\submission.csv": ("nn480-ctrl", 0.474, "ours 58064731 2026-11-06, kernel output download"),
    r"kaggle\nn480-ctrl\out\submission_baseline0465.csv": ("baseline0465", 0.465, "kernel-saved ref list; label = public v4g base score"),
    r"kaggle\nn480-ctrl\out\submission_public0466.csv": ("public0466-ctrl", 0.466, "kernel-saved ref list; label = public neural step score"),
    r"kaggle\nn480-ctrl\out\submission_reference.csv": ("reference-ctrl", None, "kernel-saved ref list, no score"),
    r"kaggle\nn480-ctrl\out\submission_e004_control.csv": ("e004", None, "kernel-saved control, no score"),
    r"kaggle\nn480-ctrl\out\submission_e006_control.csv": ("e006", None, "kernel-saved control, no score"),
    r"kaggle\nn480-ctrl\out\submission_control_V2.csv": ("ctrlV2", None, "kernel-saved control, no score"),
    r"branch_p540\kout_rrk\submission_orig.csv": ("rrk-orig", None, "kernel-saved orig (= v2np)"),
    r"branch_p540\kout_rrk\submission_public0466.csv": ("public0466-rrk", 0.466, "kernel-saved ref list (rrk copy)"),
    r"branch_p540\kout_rrk\submission_baseline0465.csv": ("baseline0465-rrk", 0.465, "kernel-saved ref list (rrk copy)"),
    r"branch_p540\kout_rrk\submission_reference.csv": ("reference-rrk", None, "kernel-saved ref list"),
    r"branch_p540\kout_rrk\submission_e004_control.csv": ("e004-rrk", None, "kernel-saved control"),
    r"branch_p540\kout_rrk\submission_e006_control.csv": ("e006-rrk", None, "kernel-saved control"),
    r"branch_p540\kout_rrk\submission_control_V2.csv": ("ctrlV2-rrk", None, "kernel-saved control"),
    r"work\out_base_v29\submission.csv": ("v29-cpu", 0.411, "ours casmi26-base-v29 v1/v2, EXPERIMENTS.md L7-8"),
    r"work\sub_casmi26-v52-frag10\submission.csv": ("v52-frag10", 0.445, "ours 2026-10-12, EXPERIMENTS.md L142"),
    r"work\sub_casmi26-v54-check\submission.csv": ("v54-check", None, "check run, score unknown"),
    r"work\phys_smoke\submission.csv": ("phys-smoke", None, "smoke, score unknown"),
}

def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

lists = {}
seen = {}
for rel, (label, score, prov) in REAL.items():
    p = os.path.join(ROOT, rel)
    if not os.path.exists(p):
        print("MISSING", rel); continue
    h = md5(p)
    df = pd.read_csv(p)
    df.columns = ["molecule_id", "smiles"]
    df["molecule_id"] = df["molecule_id"].astype(str)
    if len(df) != 400:
        print("SKIP (rows!=400)", rel, len(df)); continue
    # dummy scaffold guard: first list must not start with the CO;CCO alphabet
    first = df["smiles"].iloc[0].split(";")[0].strip()
    if first in ("CO", "CCO"):
        print("SKIP (scaffold dummy)", rel); continue
    key = h
    if key in seen:
        print(f"DUP {label} == {seen[key]} (md5 {h[:8]})")
        continue
    seen[key] = label
    rank = {}
    for mid, s in zip(df["molecule_id"], df["smiles"]):
        cands = [c.strip() for c in str(s).split(";") if c.strip()]
        rank[mid] = {c: i + 1 for i, c in enumerate(cands)}
    lists[label] = {"score": score, "prov": prov, "path": rel, "md5": h, "rank": rank}

print("\nloaded lists:", sorted(lists))

# ---------- pairwise diffs ----------
def rr(rank_map, c):
    r = rank_map.get(c)
    return 1.0 / r if r else 0.0

pair_rows = []
for a, b in itertools.combinations(sorted(lists), 2):
    A, B = lists[a], lists[b]
    r1_diff, top5_diff, top25_set_diff, any_diff = [], [], [], []
    swap12 = 0
    for mid in mids:
        ra, rb = A["rank"].get(mid, {}), B["rank"].get(mid, {})
        if not ra or not rb:
            continue
        ca = min(ra, key=ra.get); cb = min(rb, key=rb.get)
        ta = {c for c, r in ra.items() if r <= 5}; tb = {c for c, r in rb.items() if r <= 5}
        sa = {c for c, r in ra.items() if r <= 25}; sb = {c for c, r in rb.items() if r <= 25}
        if ca != cb:
            r1_diff.append(mid)
            if rb.get(ca) == 2 and ra.get(cb) == 2:
                swap12 += 1
        if ta != tb: top5_diff.append(mid)
        if sa != sb: top25_set_diff.append(mid)
        if ra != rb: any_diff.append(mid)
    if not any_diff:
        continue
    pair_rows.append({
        "A": a, "B": b, "scoreA": A["score"], "scoreB": B["score"],
        "dLB": (A["score"] - B["score"]) if (A["score"] is not None and B["score"] is not None) else None,
        "n_rank1": len(r1_diff), "n_top5": len(top5_diff), "n_top25set": len(top25_set_diff),
        "n_any": len(any_diff), "n_swap12": swap12,
        "rank1_mids": r1_diff, "top5_mids": top5_diff,
    })

# ---------- group breakdown per pair ----------
def group_of(mid):
    m = meta[mid]
    pol = "pos" if m["pos_only"] else "has-neg"
    wk = "weak" if m["weak"] else "nonweak"
    return pol, wk, m["mass_bin"], m["adduct_class"]

grp_rows = []
for pr in pair_rows:
    for kind, midsel in (("rank1", pr["rank1_mids"]), ("top5", pr["top5_mids"])):
        for mid in midsel:
            pol, wk, mb, ad = group_of(mid)
            grp_rows.append({"A": pr["A"], "B": pr["B"], "kind": kind, "mid": mid,
                             "pol": pol, "weak": wk, "mass_bin": mb, "adduct": ad})

# ---------- save ----------
with open(os.path.join(W, "lbmap_meta.json"), "w") as f:
    json.dump({m: meta[m] for m in mids}, f)
with open(os.path.join(W, "lbmap_pairs.json"), "w") as f:
    json.dump(pair_rows, f, indent=1)
pd.DataFrame(grp_rows).to_csv(os.path.join(W, "lbmap_diffs.csv"), index=False)

print("\n=== pairs (with at least one diff) ===")
for pr in pair_rows:
    print(f"{pr['A']:>16} vs {pr['B']:<16} dLB={pr['dLB']} r1={pr['n_rank1']:3d} t5={pr['n_top5']:3d} t25set={pr['n_top25set']:3d} any={pr['n_any']:3d} swap12={pr['n_swap12']}")
