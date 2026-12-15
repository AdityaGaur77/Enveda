"""Check that each proposed old->new pair is an exact, unique string replace on a511-nist."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NB = os.path.join(ROOT, "kaggle", "a511-nist", "casmi26-a511-nist.ipynb")

PAIRS = [
    ("P1 POP_W/SPEC_W/NP_W",
     "POP_W, SPEC_W, NP_W = 0.12, 0.12, 0.12",
     "POP_W, SPEC_W, NP_W = 0.12, 0.05, 0.025"),
    ("P2 LIB_HIT_GATE",
     "LIB_HIT_GATE = 0.78",
     "LIB_HIT_GATE = 0.87"),
    ("P3 EXTLIB_TAU",
     "EXTLIB_TAU = 0.80             # Verified 0.487 v14 direct-hit cosine similarity threshold",
     "EXTLIB_TAU = 0.78             # Verified 0.487 v14 direct-hit cosine similarity threshold"),
    ("P4 EXTLIB_TIER2_TAU",
     "EXTLIB_TIER2_TAU = 0.72       # Tier-2 Rank-2 hedge for cosine in [0.72, 0.80) (Rank 1 kept; zz3t3rn41 / goodpjw2008)",
     "EXTLIB_TIER2_TAU = 0.70       # Tier-2 Rank-2 hedge for cosine in [0.72, 0.80) (Rank 1 kept; zz3t3rn41 / goodpjw2008)"),
    ("P5 ENABLE_EXTLIB2",
     "ENABLE_EXTLIB2 = False        # Ablation gate: isolate N-1c on v14 ExtLib (Source A+B) before enabling Source C",
     "ENABLE_EXTLIB2 = True        # Ablation gate: isolate N-1c on v14 ExtLib (Source A+B) before enabling Source C"),
    ("P6 DUAL_MODE_MAX_PPM",
     "DUAL_MODE_MAX_PPM = 3.0             # Strict 3.0 ppm tolerance when [M+H]+ & [M-H]- agree within 25 ppm",
     "DUAL_MODE_MAX_PPM = 4.5             # Strict 3.0 ppm tolerance when [M+H]+ & [M-H]- agree within 25 ppm"),
    ("P7 NPX_LAM",
     "NPX_LAM = 0.35",
     "NPX_LAM = 0.38"),
    ("P8 NPX fallback default",
     "_NPX_LAM = float(globals().get('NPX_LAM', 0.35))",
     "_NPX_LAM = float(globals().get('NPX_LAM', 0.38))"),
    ("P9 TIMSTOF_SCALE sign",
     "    TIMSTOF_SCALE = 1.0 - (-1.5) * 1e-6",
     "    TIMSTOF_SCALE = 1.0 + (-1.5) * 1e-6"),
    ("P10 VT_RULE kmax",
     "VT_RULE = {'mode': 'score', 'c': 1.0, 'c1': 1.5, 'pmin': 1, 'kmax': 1, 'strat': 'notrestpos', 'fill': [3, 8], 'cmp1': True}",
     "VT_RULE = {'mode': 'score', 'c': 1.0, 'c1': 1.5, 'pmin': 1, 'kmax': 10, 'strat': 'notrestpos', 'fill': [3, 8], 'cmp1': True}"),
    ("P11 VT NEURAL_K",
     "VT_CFG = {'BUDGET_S': 6000, 'NEURAL': [['casmi26-scorer-v2-model/**/final_model.pt', 0.125], ['casmi-scorer-x1full/**/final_model.pt', 0.375]], 'W_TF': 0, 'W_NP': 0, 'W_LP': 0.25, 'LP': 'vt_lp_e1.npy'}",
     "VT_CFG = {'BUDGET_S': 6000, 'NEURAL': [['casmi26-scorer-v2-model/**/final_model.pt', 0.125], ['casmi-scorer-x1full/**/final_model.pt', 0.375]], 'NEURAL_K': 50, 'W_TF': 0, 'W_NP': 0, 'W_LP': 0.25, 'LP': 'vt_lp_e1.npy'}"),
    ("P12 VT session guard",
     "    cfg = dict(VT_CFG); cfg.pop('LOUD', None)",
     "    cfg = dict(VT_CFG); cfg.pop('LOUD', None)\n"
     "    _t0 = globals().get('NB_T0')                # session guard: the hidden run must end before Kaggle's 9 h limit\n"
     "    if _t0:\n"
     "        _left = 8.75 * 3600 - (time.time() - float(_t0)) - 900\n"
     "        print(f'[vt] session {(time.time() - float(_t0)) / 3600:.2f} h, overlay budget {min(float(cfg.get(\"BUDGET_S\", 6000)), _left):.0f} s', flush=True)\n"
     "        if _left <= 600:\n"
     "            raise RuntimeError('session nearly over: VT overlay skipped')\n"
     "        cfg['BUDGET_S'] = min(float(cfg.get('BUDGET_S', 6000)), _left)"),
    ("X1 NIST filter (do not apply)",
     "      if 'source_library' in meta_df.columns:  # ditygr: rule 750330, NIST rows not permitted; index kept so npy rows stay aligned\n"
     "          _nist = meta_df['source_library'].astype(str).str.contains('NIST', case=False, na=False)\n"
     "          print(f'[apex-extlib] compliance: excluded_rows={int(_nist.sum())}', flush=True)\n"
     "          meta_df = meta_df[~_nist].copy()\n",
     ""),
]

nb = json.load(open(NB, encoding="utf-8"))
code = [c for c in nb["cells"] if c.get("cell_type") == "code"]
text = "".join("".join(c.get("source", "")) for c in code)
print("code cells", len(code), "code chars", len(text))

for name, old, new in PAIRS:
    n = text.count(old)
    cells = [i for i, c in enumerate(nb["cells"])
             if "".join(c.get("source", "")).count(old)]
    print("%-28s occurrences=%d cells=%s new_already_present=%s"
          % (name, n, cells, text.count(new) if new else "-"))
