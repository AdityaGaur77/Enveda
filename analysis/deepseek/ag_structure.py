"""Structural measurement: spectrum-group sizes under the exact V10/V9 grouping
and under E1's (polarity, adduct, CE-set) grouping, from real test.parquet rows."""
import pandas as pd, numpy as np, json, os, math

df = pd.read_parquet(r"C:\Users\adity\Downloads\Enveda\data\test.parquet")
OUT = r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\r6_agg"
os.makedirs(OUT, exist_ok=True)

def parse_ce(ce):
    if ce is None: return 0.0
    if isinstance(ce, (int, float, np.floating)):
        return float(ce) if np.isfinite(ce) else 0.0
    if hasattr(ce, "tolist"): ce = ce.tolist()
    if isinstance(ce, str):
        import ast, json as _j
        try: ce = _j.loads(ce)
        except Exception:
            try: ce = ast.literal_eval(ce)
            except Exception: ce = ce.replace(",", " ").split()
    a = np.asarray(ce, float).reshape(-1); a = a[np.isfinite(a)]
    return float(a.mean()) if len(a) else 0.0

def e1_bins(ce):
    if ce is None: return ()
    if hasattr(ce, "tolist"): ce = ce.tolist()
    vals = ce if isinstance(ce, (list, tuple)) else (ce,)
    b = set()
    for x in vals:
        try: v = float(x)
        except Exception: return ()
        if not np.isfinite(v) or v < 0: return ()
        b.add(10 * math.floor(v / 10))
    return tuple(sorted(b))

v10_groups = {}
e1_groups = {}
for r in df.itertuples(index=False):
    mid = str(r.molecule_id)
    ce = r.collision_energy_ev
    cemean = parse_ce(ce)
    pol = 1 if str(r.ionization_mode).lower().startswith("pos") else -1
    ad = str(r.adduct)
    key10 = (ad, round(cemean / 5.0) * 5.0, pol, round(float(r.precursor_mz), 1))
    keye1 = (str(r.ionization_mode).strip().lower(), ad, e1_bins(ce))
    v10_groups.setdefault(mid, {}).setdefault(key10, 0)
    v10_groups[mid][key10] += 1
    e1_groups.setdefault(mid, {}).setdefault(keye1, 0)
    e1_groups[mid][keye1] += 1

def stats(groups, label):
    sizes = [s for g in groups.values() for s in g.values()]
    ngroups = [len(g) for g in groups.values()]
    nspec = [sum(g.values()) for g in groups.values()]
    multi = sum(1 for s in sizes if s >= 2)
    return {"label": label, "n_molecules": len(groups),
            "n_groups": int(sum(ngroups)),
            "mean_groups_per_mol": float(np.mean(ngroups)),
            "mol_with_ge2_groups": int(sum(1 for x in ngroups if x >= 2)),
            "frac_mol_ge2_groups": float(np.mean([x >= 2 for x in ngroups])),
            "groups_singleton": int(sum(1 for s in sizes if s == 1)),
            "groups_multi": int(multi),
            "frac_groups_multi": float(multi / len(sizes)),
            "max_group_size": int(max(sizes)),
            "mean_group_size": float(np.mean(sizes))}

res = {"v10_grouping": stats(v10_groups, "v10"),
       "e1_grouping": stats(e1_groups, "e1")}
json.dump(res, open(os.path.join(OUT, "structure_test.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
