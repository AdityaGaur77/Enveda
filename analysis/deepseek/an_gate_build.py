"""AN_GATE: measure the lib_max gate, build two patched notebooks."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
HB = ROOT / "work/hardbench"
WORK = ROOT / "analysis/deepseek/work"
OUT = ROOT / "analysis/deepseek/out_class3"
NB_AN = ROOT / "kaggle/p514-analog/casmi26-p514-analog.ipynb"
AN_GATE = ROOT / "analysis/deepseek/casmi26-p514-angate.ipynb"
AN_GATEBF = ROOT / "analysis/deepseek/casmi26-p514-angatebf.ipynb"
SIZE_LIMIT = 1048576


def build_gated_cell(an_src, gate_tau=0.9):
    """Insert the lib_max gate into the analog cell source.

    Returns the gated source string, or None on failure."""
    lines = an_src.splitlines()

    # find the two insertion points
    setup_before = None   # insert gate SETUP before this line index
    check_after = None    # insert gate CHECK after this line index
    loop_indent = ""
    for j, ln in enumerate(lines):
        if "for mid in sub.molecule_id" in ln:
            setup_before = j
            loop_indent = ln[:len(ln) - len(ln.lstrip())]
        if "if base is None:" in ln:
            check_after = j
        if setup_before is not None and check_after is not None:
            break
    if setup_before is None or check_after is None:
        print("ERROR: could not find insertion points")
        return None

    # gate setup: at the SAME indentation as the `for mid` loop (12 spaces typically)
    gate_setup = (
        f"{loop_indent}# ── lib_max gate: skip molecules with library_max >= {gate_tau} ──\n"
        f"{loop_indent}_gate_map = {{}}\n"
        f"{loop_indent}try:\n"
        f"{loop_indent}    import glob as _glob_g\n"
        f"{loop_indent}    _evp = sorted(_glob_g.glob('/kaggle/input/**/frozen_candidate_evidence.parquet',\n"
        f"{loop_indent}                                recursive=True), key=len)\n"
        f"{loop_indent}    if _evp:\n"
        f"{loop_indent}        _ev = pd.read_parquet(_evp[0], columns=['molecule_id', 'library_max'])\n"
        f"{loop_indent}        _gate_map = _ev.groupby('molecule_id').library_max.max().to_dict()\n"
        f"{loop_indent}        _n_skip = sum(1 for v in _gate_map.values() if v >= {gate_tau})\n"
        f"{loop_indent}        print(f'[analog-gate] tau={gate_tau}: {{_n_skip}}/{{len(_gate_map)}} skipped',\n"
        f"{loop_indent}              flush=True)\n"
        f"{loop_indent}    else:\n"
        f"{loop_indent}        print('[analog-gate] no evidence file: gate OFF', flush=True)\n"
        f"{loop_indent}except Exception as _eg:\n"
        f"{loop_indent}    print(f'[analog-gate] {{_eg!r}}: gate OFF', flush=True)\n"
    )

    # gate check: inside the for loop, AFTER the `if base is None: continue` block
    check_indent = loop_indent + "    "  # one level deeper than the for loop
    gate_check = (
        f"{check_indent}# lib_max gate\n"
        f"{check_indent}if _gate_map.get(mid, 0.0) >= {gate_tau}:\n"
        f"{check_indent}    out[mid] = base\n"
        f"{check_indent}    continue\n"
    )

    # build the new source: insert setup before the for loop, check after the continue
    new_lines = lines[:setup_before] + gate_setup.splitlines() + lines[setup_before:]
    # re-find: the `continue` line after `if base is None:` (shifted by the setup insertion)
    new_continue_idx = None
    for j in range(check_after + 1 - 0, len(new_lines)):
        if "continue" in new_lines[j] and "if base is None" in new_lines[j - 1]:
            new_continue_idx = j
            break
    if new_continue_idx is None:
        # fallback: just find the first continue after the shifted check_after
        new_continue_idx = check_after + len(gate_setup.splitlines()) + 1
    new_lines = new_lines[:new_continue_idx + 1] + gate_check.splitlines() + new_lines[new_continue_idx + 1:]
    return "\n".join(new_lines)


def main():
    # ==== PART 1: GATE MEASUREMENT ====
    print("=== GATE MEASUREMENT ===\n")
    hb_cand = pd.read_parquet(HB / "bench_hard.parquet", columns=["mid", "nn_cos"])
    hb_mols = pd.read_parquet(HB / "bench_hard_mols.parquet", columns=["mid", "key"])
    lib_max = hb_cand.groupby("mid").nn_cos.max().reset_index()
    lib_max.columns = ["mid", "lib_max"]
    lib_max["key"] = lib_max.mid.map(dict(zip(hb_mols.mid, hb_mols.key)))

    msg = pd.read_csv(ROOT / "ext/massspecgym/MassSpecGym.tsv", sep="\t",
                      usecols=["inchikey", "fold"], low_memory=False)
    msg["k14"] = msg.inchikey.astype(str).str[:14]
    train_keys = {k for k, f in zip(msg.k14, msg.fold) if f == "train"}
    lib_max["in_msg_train"] = lib_max.key.isin(train_keys)
    nt = lib_max[~lib_max.in_msg_train]

    COST_PER_MOL = -0.0544   # per NOT_TRAIN molecule, insert-after, from an_order_run.py
    NON_CLASS3 = 0.60
    GAIN = 0.0775            # already board-rescaled

    print(f"hardbench NOT_TRAIN: {len(nt)} mols\n")
    gate_table = []
    for tau in (0.7, 0.8, 0.9):
        frac = float((nt.lib_max < tau).mean())
        cost = COST_PER_MOL * frac * NON_CLASS3
        net = GAIN + cost
        gate_table.append(dict(tau=tau, frac=round(frac, 3), cost=round(cost, 4), net=round(net, 4)))
        print(f"  τ={tau}: {frac:.1%} pass → cost {cost:+.4f} → NET {net:+.4f}")

    print(f"\n  ungated: cost {COST_PER_MOL * NON_CLASS3:+.4f} → NET {GAIN + COST_PER_MOL * NON_CLASS3:+.4f}")

    # ==== PART 2: BUILD PATCHED NOTEBOOKS ====
    print("\n=== BUILDING PATCHED NOTEBOOKS ===\n")
    nb = json.loads(NB_AN.read_text(encoding="utf-8"))
    n_cells = len(nb["cells"])
    an_src = "".join(nb["cells"][30]["source"])
    print(f"p514-analog: {n_cells} cells, analog cell 30: {len(an_src)} chars")

    # build the gated cell
    gated = build_gated_cell(an_src, gate_tau=0.9)
    if gated is None:
        print("FAILED to build gated cell")
        return

    try:
        compile(gated, "<gated>", "exec")
        print("gated analog cell compiles OK")
    except SyntaxError as e:
        print(f"COMPILE ERROR: {e}")
        # dump the area around the error
        elines = gated.splitlines()
        for j in range(max(0, e.lineno - 3), min(len(elines), e.lineno + 3)):
            print(f"  {j+1}: {repr(elines[j])}")
        return

    # notebook 1: angate (same cell order, gated analog cell)
    nb1 = json.loads(NB_AN.read_text(encoding="utf-8"))
    nb1["cells"][30]["source"] = gated.splitlines(keepends=True)
    sz1 = sum(len("".join(c.get("source", ""))) for c in nb1["cells"])
    AN_GATE.write_text(json.dumps(nb1, indent=1, ensure_ascii=False), encoding="utf-8")
    fs1 = AN_GATE.stat().st_size
    print(f"\nangate: {len(nb1['cells'])} cells, source {sz1} B, file {fs1} B "
          f"({'OK' if fs1 < SIZE_LIMIT else 'TOO LARGE'})")

    # notebook 2: angatebf (move analog cell before the fusion cell, gated)
    nb2 = json.loads(NB_AN.read_text(encoding="utf-8"))
    nb2["cells"][30]["source"] = gated.splitlines(keepends=True)
    # find the fusion cell (the last code cell before the analog cell that has rerank_multi)
    fusion_idx = None
    for i in range(29, -1, -1):
        c = nb2["cells"][i]
        if c["cell_type"] != "code":
            continue
        s = "".join(c.get("source", []))
        if "rerank_multi" in s:
            fusion_idx = i
            break
    print(f"fusion cell: {fusion_idx}")
    if fusion_idx is not None and 30 > fusion_idx:
        cell = nb2["cells"].pop(30)
        nb2["cells"].insert(fusion_idx, cell)
        print(f"  moved analog cell 30 → {fusion_idx}")
    sz2 = sum(len("".join(c.get("source", ""))) for c in nb2["cells"])
    AN_GATEBF.write_text(json.dumps(nb2, indent=1, ensure_ascii=False), encoding="utf-8")
    fs2 = AN_GATEBF.stat().st_size
    print(f"angatebf: {len(nb2['cells'])} cells, source {sz2} B, file {fs2} B "
          f"({'OK' if fs2 < SIZE_LIMIT else 'TOO LARGE'})")

    # verify compile
    for label, nbx in (("angate", nb1), ("angatebf", nb2)):
        errs = 0
        for i, c in enumerate(nbx["cells"]):
            if c["cell_type"] != "code":
                continue
            try:
                compile("".join(c.get("source", [])), f"cell{i}", "exec")
            except SyntaxError as e:
                print(f"  {label} cell {i} DOES NOT COMPILE: {e}")
                errs += 1
        print(f"  {label}: {'all cells compile' if errs == 0 else f'{errs} ERRORS'}")

    json.dump(dict(gate_table=gate_table,
                   angate=dict(cells=len(nb1["cells"]), file_size=fs1, compiles=errs == 0),
                   angatebf=dict(cells=len(nb2["cells"]), file_size=fs2)),
              open(OUT / "an_gate_build.json", "w"), indent=1)
    print("\nwrote out_class3/an_gate_build.json")


if __name__ == "__main__":
    main()
