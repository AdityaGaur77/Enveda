"""How well do the cached ICE/GL outputs cover the r5-clean top-25, and does an exact
ICE-blind region differ from the [M+H]+ proxy?"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(r"C:/Users/adity/Downloads/Enveda")
W = R / "analysis/deepseek/work"
sys.path.insert(0, str(R / "analysis/deepseek"))
import n1_leakfree as n  # noqa: E402

ICE = json.loads((W / "brsig_ice_out.json").read_text(encoding="utf8"))
GL = json.loads((W / "brsig_gl_out.json").read_text(encoding="utf8"))
ICE2 = json.loads((W / "brsig_ice_out2.json").read_text(encoding="utf8"))

c41 = n.load_c41()
for mode in ("nnpop", "san", "nnonly"):
    Q, spectra = n.load_lists(c41, mode)
    blind, exact_blind, has_ice_gl = [], [], []
    rows = []
    for d in Q:
        L = d["S"]
        di = ICE.get(d["qk"]) or {}
        dg = GL.get(d["qk"]) or {}
        hi = any(di.get(s) is not None for s in L)
        hg = any(dg.get(s) is not None for s in L)
        d2 = ICE2.get(d["qk"]) or {}
        hi2 = any(d2.get(s) is not None for s in L)
        rows.append((d["qk"], d["has_mh"], hi, hg, hi2, d["t"]))
        if not d["has_mh"]:
            blind.append(d["qk"])
        if not hi and not hg:
            exact_blind.append(d["qk"])
        if hi or hg:
            has_ice_gl.append(d["qk"])
    df = pd.DataFrame(rows, columns=["qk", "has_mh", "has_ice", "has_gl", "has_ice2", "t"])
    print(f"== {mode}: lists {len(Q)} | no[M+H]+ {len(blind)} | exact blind {len(exact_blind)} | any ICE/GL {len(has_ice_gl)}"
          f" | ICE-any {int(df.has_ice.sum())} GL-any {int(df.has_gl.sum())} ICE2-any {int(df.has_ice2.sum())}")
    print("   no[M+H]+ subset of exact blind:", set(blind) <= set(exact_blind))
    extra = set(exact_blind) - set(blind)
    print("   exact-blind but covered by [M+H]+:", len(extra), "truth@1", int((df[df.qk.isin(extra)].t == 1).sum()),
          "truth-present", int((df[df.qk.isin(extra)].t > 0).sum()))
    print("   no[M+H]+ truth@1", int((df[df.qk.isin(blind)].t == 1).sum()), "truth-present", int((df[df.qk.isin(blind)].t > 0).sum()))
    if mode == "nnpop":
        print("   ICE2 vs ICE rows diff:", int((df.has_ice2 != df.has_ice).sum()))
