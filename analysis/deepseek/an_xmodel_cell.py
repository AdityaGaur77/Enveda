# ===== XMODEL: promote the engine-1 rank-1 to output rank 2 when the fusion overrode it =====
# Drop-in cell for the p514-kz deployment (place immediately BEFORE the ANALOG cell, cell 30,
# after the ICE/GL fusion cell has written submission.csv). Measured on the SIM bench
# (analysis/deepseek/an_xmodel.md, 348 real final-25 lists, md5 split-half):
#   test half dMRR@25 +0.0186 [95% CI +0.0104, +0.0272]; full +0.0181 [+0.0116, +0.0249];
#   fired 48/348 (13.8%), 36 wins / 4 losses / 308 ties; rank 1 never moves; list stays 25 rows.
# Rule (one per molecule): let P = the candidate the base pipeline (engine-1) ranked first
# (rank_rows.parquet, v_rank == 1 -- the frozen run must ship with CFG DUMP_ROWS=1, the same
# flag the SIM bench used). If P exists, P != current rank 1, P is already inside the current
# 25-list, and P is not already at rank 2: remove P from its position and insert it at rank 2
# (the 25-set is unchanged). Everything else passes through untouched.
# Failure modes, all fail-closed to byte-identical submission.csv: rank_rows.parquet missing /
# unreadable / stale (mid set mismatch beyond _XM_MAX_MISSING), P not found in the list, any
# per-row exception, any global exception. No truth information is read anywhere.

_XMODEL_VERSION = "xmodel-1.0.0"
_XM_MAX_MISSING = 0.60   # fail closed if >60% of submission mids are absent from rank_rows


def _xm_load_picks(rr_path):
    """{mid: smiles of the engine-1 rank-1 candidate} from the DUMP_ROWS artifact."""
    import pandas as pd
    rr = pd.read_parquet(rr_path, columns=["mid", "smiles", "v_rank"])
    rr = rr[rr.v_rank == 1]
    return {str(m): str(s) for m, s in zip(rr.mid, rr.smiles)}


def _xm_insert_rank2(lst, pick):
    """Remove `pick` from lst and insert at rank 2; the set of members is unchanged."""
    if len(lst) < 2 or pick not in lst or lst[0] == pick or lst[1] == pick:
        return None
    out = [s for s in lst if s != pick]
    out.insert(1, pick)
    return out[:25] if len(out) > 25 else out


def xmodel_cell(root="/kaggle/working"):
    """Rewrite submission.csv with the engine-1 pick promoted to rank 2 where the fusion
    overrode it. Global fail-closed: any problem leaves the file byte-identical."""
    import os
    import pandas as pd
    sub_path = os.path.join(root, "submission.csv")
    rr_path = os.path.join(root, "rank_rows.parquet")
    try:
        if not os.path.exists(rr_path):
            print(f"[{_XMODEL_VERSION}] rank_rows.parquet not found (frozen run needs DUMP_ROWS=1); no-op")
            return 0
        before = open(sub_path, "rb").read()
        sub = pd.read_csv(sub_path)
        orig_smiles = list(sub.smiles)
        picks = _xm_load_picks(rr_path)
        mids = [str(m) for m in sub.molecule_id]
        known = sum(1 for m in mids if m in picks)
        if known < _XM_MAX_MISSING * len(mids):
            print(f"[{_XMODEL_VERSION}] rank_rows covers {known}/{len(mids)} mids (stale?); no-op")
            return 0
        fired = 0
        out_smiles = []
        for m, s in zip(mids, sub.smiles):
            lst = [x for x in str(s).split(";") if x]
            new = None
            try:
                new = _xm_insert_rank2(lst, picks.get(m))
            except Exception:
                new = None
            if new is not None and sorted(new) == sorted(lst) and len(new) == len(lst):
                lst = new
                fired += 1
            out_smiles.append(";".join(lst))
        if fired == 0:
            print(f"[{_XMODEL_VERSION}] fired on 0 molecules; submission.csv unchanged")
            return 0
        sub["smiles"] = out_smiles
        tmp = sub_path + ".xmodel_tmp"
        sub.to_csv(tmp, index=False)
        with open(tmp, "rb") as f:
            after = f.read()
        # row-level multiset guard: every row's candidate set preserved
        for m, a, b in zip(mids, orig_smiles, out_smiles):
            if sorted(str(a).split(";")) != sorted(str(b).split(";")):
                os.remove(tmp)
                print(f"[{_XMODEL_VERSION}] multiset guard failed on {m}; no-op")
                return 0
        os.replace(tmp, sub_path)
        print(f"[{_XMODEL_VERSION}] promoted engine-1 pick to rank 2 on {fired}/{len(mids)} molecules")
        return fired
    except Exception as _e:
        print(f"[{_XMODEL_VERSION}] failed closed ({_e!r}); submission.csv unchanged")
        try:
            if os.path.exists(sub_path + ".xmodel_tmp"):
                os.remove(sub_path + ".xmodel_tmp")
        except Exception:
            pass
        return 0


# ---- call site (uncomment in the notebook, immediately before the ANALOG cell): ----
# _XM_FIRED = xmodel_cell("/kaggle/working")
