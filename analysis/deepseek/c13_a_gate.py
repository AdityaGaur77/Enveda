"""C13_A: which cell-41 gate blocks the r5 lists with truth at rank 1/2 that arm b did not fire on."""
import n1_leakfree as n
c41 = n.load_c41(); Q, _ = n.load_lists(c41, "san"); n.prepare_votes(Q, c41)
for d in Q:
    if d["t"] in (1, 2):
        rl = [round(d["raw"][m].get(d["S"][0]), 3) for m in n.MODELS]; rc = [round(d["raw"][m].get(d["S"][1]), 3) for m in n.MODELS]
        print(d["qk"], "t", d["t"], "h", d["h"], "mh", d["has_mh"], "weak", d["weak"], "valid", d["rank2_valid"], "votes", d["votes"],
              "fused", round(d["fused_margin"], 3), "lead", rl, "chal", rc)
