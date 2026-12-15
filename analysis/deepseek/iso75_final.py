"""AN_ISO75 stage F: audited labels, merged table, summary statistics."""
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work")

# Audited labels. T1 positional/attachment permutation on an unchanged ring-size
# skeleton; T2 ring system changes; T3 sugar; T4 bond-order/oxidation; T5 other family.
T = {
    "m_s012ac": ("T1", "lactone carbonyl moved one atom around the same 6-ring"),
    "m_s012bd": ("T1", "catechol OH positions swapped inside one ring"),
    "m_s036d8": ("T1", "OH moved between steroid ring carbons"),
    "m_s05020": ("T1", "lactone O/C order swapped in the same 5-ring"),
    "m_s067de": ("T5", "formula C33H30N4O2 vs C28H31N4O4; unrelated scaffolds"),
    "m_s08636": ("T2", "open chain vs epoxide ring (0 vs 1 ring)"),
    "m_s0b75e": ("T2", "indole 5-ring vs amide; ring count 5.5.6 vs 6.6"),
    "m_s0deab": ("T1", "OH position on the cyclohexanepentol ring"),
    "m_s0f1f0": ("T1", "N and C order in the saturated ring, same ring sizes"),
    "m_s101a8": ("T2", "ring opened: 5.6 vs 5"),
    "m_s13bde": ("T2", "furan vs pyran: 5.6.6.6 vs 6.6.6.6"),
    "m_s15522": ("T2", "7-ring vs 6-ring"),
    "m_s1cfb3": ("T2", "5-ring vs 6-ring ether"),
    "m_s243e2": ("T1", "N-methyl / N-H positions swapped on the purine"),
    "m_s26722": ("T3", "disaccharide identity/attachment (rhamnose vs glucose link)"),
    "m_s27d6c": ("T5", "formula gains F3; unrelated scaffolds"),
    "m_s2c44e": ("T3", "sugar chain attachment order changed"),
    "m_s37e2a": ("T1", "furan O position in the tricyclic lactone"),
    "m_s39f3f": ("T1", "OH positions on the quinic acid ring"),
    "m_s3f8b9": ("T3", "second sugar C- vs O-linked"),
    "m_s40d88": ("T2", "ring count/fusion change 6.6.6 vs 6.6"),
    "m_s441c5": ("T1", "methyl position on the steroid nucleus"),
    "m_s4496e": ("T1", "ring O vs C position in the dihydrobenzofuran"),
    "m_s45cc1": ("T5", "cyclopentane acid vs butenolide; MCS 11/16"),
    "m_s4ae71": ("T1", "OH positions on the flavonoid A ring"),
    "m_s4df4e": ("T1", "ring O/C positions in the polycyclic lactone"),
    "m_s4f3d1": ("T2", "extra 7-ring"),
    "m_s4f642": ("T1", "OH/NH2/COOH positions on the benzene ring"),
    "m_s4f9d1": ("T2", "extra ring: 5.6.6.6.6 vs 5.6.6.6"),
    "m_s4fd42": ("T1", "OMe position on the indole ring"),
    "m_s53e0e": ("T2", "ring opened: 5.6.6 vs 5.6"),
    "m_s59be3": ("T1", "N for C inside the same-size ring, plus H shift"),
    "m_s5bc61": ("T4", "N-oxide vs tertiary amine + OH"),
    "m_s5d366": ("T1", "OH position on the steroid"),
    "m_s5d9a5": ("T1", "OH position on the steroid"),
    "m_s602c6": ("T2", "macrocycle opened: 11.12 ring vs none"),
    "m_s63480": ("T1", "methyl branch position on the C10 chain"),
    "m_s676ea": ("T5", "xanthone vs benzopyrylium fusion, shared MCS 8 atoms"),
    "m_s69791": ("T1", "OMe/OH positions on the flavone"),
    "m_s738da": ("T1", "OH position on the cinnamoyl phenyl"),
    "m_s75e2e": ("T5", "formula C37H44ClNO6 vs C33H39N3O8; unrelated"),
    "m_s7a9d3": ("T2", "5.6 vs 5.5.6 ring system"),
    "m_s7b2e3": ("T3", "sugar count/orders and acid vs ester on the sugar"),
    "m_s81acc": ("T4", "C=N vs C=C bond order in the indolenine half"),
    "m_s82c1b": ("T5", "xanthone vs aurone fusion, shared MCS 9 atoms"),
    "m_s8eb2c": ("T3", "sugar ester vs glycoside on the triterpene"),
    "m_s934b5": ("T2", "5-ring opened: 5.6.6 vs 6.6"),
    "m_s970c2": ("T3", "galloyl on sugar CH2 vs anomeric O"),
    "m_s9874f": ("T3", "5- vs 6-membered sugar ring"),
    "m_sa2200": ("T5", "formula C8H11N5O3 vs C8H15NO4; unrelated"),
    "m_sa3d9a": ("T1", "OH position and one double bond shifted"),
    "m_saa52a": ("T1", "C-glucosyl position on the flavone"),
    "m_saacca": ("T1", "OH position on the 13-membered ring"),
    "m_sb2629": ("T2", "5-ring acetal opened / ring sizes 5.6* vs 6*"),
    "m_sb2d31": ("T2", "chromanone ring opened to chalcone"),
    "m_sb3e11": ("T1", "two OH positions on the coumarin"),
    "m_sb9527": ("T3", "sugar chain attachment order changed"),
    "m_sb9c6c": ("T2", "5- vs 6-ring in the triterpene"),
    "m_sc0289": ("T1", "glucosyl and OH positions swapped"),
    "m_sc3b51": ("T1", "two OMe positions on the flavone"),
    "m_sd038c": ("T2", "chromanone ring opened to chalcone"),
    "m_sd7817": ("T3", "ribose vs deoxy-ribose (sugar OH/ring O)"),
    "m_sd893d": ("T2", "ring sizes 5.5.5.6.6 vs 5.6.6.6"),
    "m_sd9f75": ("T1", "glucosyl and OMe positions swapped"),
    "m_se0327": ("T1", "OH position on the flavonoid"),
    "m_se2c74": ("T4", "carbamate/ester connectivity and tautomer"),
    "m_se6a70": ("T2", "ketone 7-ring vs epoxide 3-ring"),
    "m_se8fd7": ("T1", "OH position on the steroid"),
    "m_secf7e": ("T3", "terminal sugar attachment to the middle sugar"),
    "m_seec4b": ("T1", "biaryl attachment point moved in the vindoline half"),
    "m_sf1c84": ("T3", "furanose vs pyranose sugar"),
    "m_sf7c0a": ("T2", "5-ring opened, ring sizes 5.6.6.6 vs 5.5.6.6.6"),
    "m_sf8d1e": ("T2", "macrocycle 14 vs 13 and lactone vs amide"),
    "m_sfd71f": ("T1", "OH position on the steroid"),
    "m_sffe3c": ("T2", "two rings changed: 5.6.6 vs 6.6.6.6"),
}
NAME = {"T1": "positional/attachment permutation, same ring-size skeleton",
        "T2": "ring system changes (size, count, fusion, opening)",
        "T3": "sugar / glycoside change",
        "T4": "bond order / oxidation state on the same skeleton",
        "T5": "different formula or unrelated family"}

p = pd.read_parquet(W / "iso75_pairs.parquet")
t = pd.read_csv(W / "iso75_types.csv")
f = pd.read_parquet(W / "iso75_feats.parquet")
x = p.merge(t[["mid", "mcs", "mcs_frac", "same_ring_sizes", "ring_t", "ring_i",
               "n_sugar_t", "n_sugar_i", "un_t", "un_i", "type"]]
            .rename(columns={"mcs": "mcs_exact", "mcs_frac": "mcs_frac_exact",
                             "same_ring_sizes": "ring_sizes_equal"}), on="mid")
x = x.merge(f[["mid", "peaks_n", "peaks_t", "peaks_i", "peak_adduct"]], on="mid", how="left")
sc = pd.read_csv(W / "iso75_scaff.csv")[["mid", "scaff_equal", "gen_equal"]]
x = x.merge(sc, on="mid")
assert len(x) == 75 and set(x.mid) == set(T), (len(x), set(x.mid) ^ set(T))
x["audit_type"] = x.mid.map(lambda m: T[m][0])
x["reason"] = x.mid.map(lambda m: T[m][1])

print("AUDITED TYPE COUNTS")
print(x.audit_type.value_counts().to_string())
print((x.audit_type.value_counts(normalize=True) * 100).round(1).to_string())
print("\nMECHANICAL vs AUDITED")
print(pd.crosstab(x.type, x.audit_type).to_string())
print("\nformula same", int(x.formula_equal.sum()), "/75")
print("T median/mean", round(x.tan_morgan.median(), 3), round(x.tan_morgan.mean(), 3))
print("MCS frac median/mean", round(x.mcs_frac_exact.median(), 3), round(x.mcs_frac_exact.mean(), 3))
print("MCS frac quartiles", np.round(np.quantile(x.mcs_frac_exact, [0.1, 0.25, 0.5, 0.75, 0.9]), 3).tolist())
print("dPop median", round(x.d_pop.median(), 2), "truth more popular:",
      int((x.d_pop < 0).sum()), "/", int(x.d_pop.notna().sum()))
print("NP delta median", round((x.np_score_i - x.np_score_t).median(), 2))
print("\npeaks covered", int(x.peaks_n.notna().sum()), "/75")
q = x[x.peaks_n.notna()]
print("truth explains more peaks:", int((q.peaks_t > q.peaks_i).sum()),
      "| equal:", int((q.peaks_t == q.peaks_i).sum()),
      "| fewest:", int((q.peaks_t < q.peaks_i).sum()))
print("peak-differ mids", q[q.peaks_t != q.peaks_i][["mid", "formula_equal"]].to_string(index=False))
print("truth peak frac median", round((q.peaks_t / q.peaks_n).median(), 3),
      "| impostor", round((q.peaks_i / q.peaks_n).median(), 3))
print("\nship ranks", x.ship.value_counts().sort_index().to_dict())
print("T1 with same Murcko scaffold:", int(x[(x.audit_type == 'T1') & (x.scaff_equal == 1)].shape[0]), "/32")
print("T1 MCS>=0.9:", int((x[x.audit_type == 'T1'].mcs_frac_exact >= 0.9).sum()))
print("T1 formula same:", int(x[x.audit_type == 'T1'].formula_equal.sum()))
print("T2 formula same:", int(x[x.audit_type == 'T2'].formula_equal.sum()), "/22")
print("T3 formula same:", int(x[x.audit_type == 'T3'].formula_equal.sum()), "/11")
x.to_csv(W / "iso75_final.csv", index=False)

# markdown rows
def mcs_str(r):
    return f"{r.mcs_exact}/{int(round(r.mcs_exact / r.mcs_frac_exact)) if r.mcs_frac_exact else 0} ({r.mcs_frac_exact:.2f})"

def f1(v):
    return "-" if pd.isna(v) else f"{v:.1f}"

lines = []
for _, r in x.sort_values(["audit_type", "mid"]).iterrows():
    pk = (f"{r.peaks_t:.0f}/{r.peaks_n:.0f} vs {r.peaks_i:.0f}/{r.peaks_n:.0f}"
          if pd.notna(r.peaks_n) else "-")
    ring = "same" if r.ring_sizes_equal == 1 else f"{r.ring_t or 'none'} -> {r.ring_i or 'none'}"
    lines.append(f"| {r.mid[2:]} | {r.ship} | {int(r.formula_equal)} | {r.tan_morgan:.2f} | "
                 f"{r.mcs_exact} ({r.mcs_frac_exact:.2f}) | {ring} | {r.reason} | {pk} | "
                 f"{f1(r.t_pop)}/{f1(r.i_pop)} | {f1(r.np_score_t)}/{f1(r.np_score_i)} | {r.audit_type} |")
(W / "iso75_table.md").write_text("\n".join(lines), encoding="utf-8")
print("\nwrote", W / "iso75_table.md", len(lines), "rows")
