import json
W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/"
O = json.load(open(W + "brsig_price_final.json"))
checks = [
    ("six", "REF_N44", dict(fires=5, resc=2, brk=1)),
    ("six", "REF_N44_F", dict(fires=0)),
    ("six", "S1_only", dict(fires=7, resc=1, brk=1)),
    ("six", "S1_any_only", dict(fires=11, resc=1, brk=1)),
    ("six", "S2_only", dict(fires=17, resc=1, brk=7)),
    ("six", "S2c_only", dict(fires=13, resc=1, brk=4)),
    ("six", "S3_only", dict(fires=3, resc=0, brk=0)),
    ("sangl", "REF_N44", dict(fires=25, resc=6, brk=2)),
    ("sangl", "S1_only", dict(fires=24, resc=8, brk=0)),
    ("sangl", "S1_strict", dict(fires=8, resc=5, brk=0)),
    ("sangl", "S2_only", dict(fires=19, resc=7, brk=1)),
    ("sangl", "S3_only", dict(fires=0)),
]
bad = 0
for mode, g, exp in checks:
    v = O[mode][g]
    for k, want in exp.items():
        if v[k] != want:
            print("MISMATCH", mode, g, k, v[k], "want", want)
            bad += 1
nj = [("six", "NJ_S1", 0.00, 0.23), ("six", "NJ_S2", -3.00, -0.74), ("sangl", "NJ_S1", 4.00, 1.77)]
for mode, g, clean, test in nj:
    v = O[mode][g]
    if abs(v["clean_net"] - clean) > 0.01 or abs(v["test_mean"] - test) > 0.02:
        print("NJ MISMATCH", mode, g, v["clean_net"], v["test_mean"])
        bad += 1
print("checks done, mismatches:", bad)
# per-set S1 (sangl)
by = O["sangl"]["BYSET_S1_only"]
for k in ("r5", "r5x", "r8"):
    v = by[k]
    print("sangl S1_only", k, "fires", v["fires"], "resc", v["resc"], "brk", v["brk"])
