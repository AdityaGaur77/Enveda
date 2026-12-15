# ===== BR_TOP: precursor-dehydration zero-OH rank-1/2 swap; append AFTER p531r2b cell 41 =====
# Frozen rule: for a molecule with [M-H2O+H]+, [M-2H2O+H]+, or [M-H2O-H]-, swap ranks 1 and 2
# iff rank 1 has zero RDKit [OX2H] matches and rank 2 has at least one. Nothing else changes.
BR_TOP_H2O_ON = False  # NO-GO offline; enable only for a deliberate, separately approved board probe.
_BR_TOP_H2O_ADDUCTS = frozenset(("[M-H2O+H]+", "[M-2H2O+H]+", "[M-H2O-H]-"))
_BR_TOP_H2O_BAD = frozenset(("", "C", "CC", "CCC"))


def _br_top_h2o_decisions(sub, test):
    import pandas as pd
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    pat = Chem.MolFromSmarts("[OX2H]")
    wet = set(test.molecule_id[test.adduct.isin(_BR_TOP_H2O_ADDUCTS)].astype(str))
    cache = {}

    def oh(smi):
        if smi not in cache:
            mol = Chem.MolFromSmiles(str(smi))
            cache[smi] = -1 if mol is None else len(mol.GetSubstructMatches(pat))
        return cache[smi]

    fires = []
    for i, (mid, text) in enumerate(zip(sub.molecule_id.astype(str), sub.smiles)):
        if mid not in wet:
            continue
        L = [x for x in str(text).split(";") if x]
        if len(L) < 2 or L[0] in _BR_TOP_H2O_BAD or L[1] in _BR_TOP_H2O_BAD:
            continue
        a, b = oh(L[0]), oh(L[1])
        if a == 0 and b > 0:
            fires.append(dict(index=i, molecule_id=mid, lead=L[0], challenger=L[1], lead_oh=a, challenger_oh=b))
    return fires


def _br_top_h2o_apply(sub, fires):
    import pandas as pd
    out = sub.copy()
    values = list(out.smiles)
    for f in fires:
        i = f["index"]
        L = [x for x in str(values[i]).split(";") if x]
        assert len(L) >= 2 and L[0] == f["lead"] and L[1] == f["challenger"]
        L[0], L[1] = L[1], L[0]
        values[i] = ";".join(L)
    out = out.assign(smiles=values)
    assert len(out) == len(sub) and list(out.molecule_id) == list(sub.molecule_id)
    for a, b in zip(sub.smiles, out.smiles):
        from collections import Counter
        assert Counter(a.split(";")) == Counter(b.split(";"))
    return out


def _br_top_h2o_run(work="/kaggle/working"):
    import glob, json, os
    import pandas as pd
    if not BR_TOP_H2O_ON:
        return dict(status="disabled", fires=0)
    comp = str(globals().get("COMP", globals().get("INPUT", "/kaggle/input")))
    paths = sorted(glob.glob(os.path.join(comp, "**", "test.parquet"), recursive=True), key=len)
    if not paths:
        raise FileNotFoundError("test.parquet not found")
    test = pd.read_parquet(paths[0], columns=["molecule_id", "adduct"])
    sub_path = os.path.join(work, "submission.csv")
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ["molecule_id", "smiles"]
    fires = _br_top_h2o_decisions(sub, test)
    out = _br_top_h2o_apply(sub, fires)
    rerun = bool(globals().get("IS_RERUN", False) or os.environ.get("KAGGLE_IS_COMPETITION_RERUN"))
    audit = dict(rule="dehydration & OH(rank1)==0 & OH(rank2)>0 => swap 1/2",
                 rerun=rerun, dehydration_molecules=int(test.molecule_id[test.adduct.isin(_BR_TOP_H2O_ADDUCTS)].nunique()),
                 fires=len(fires), changed=int((sub.smiles != out.smiles).sum()), fired=fires)
    if not rerun:
        out.to_csv(os.path.join(work, "br_top_h2o_dryrun.csv"), index=False)
        audit["status"] = "dry_run_only"
    elif fires:
        sub.to_csv(os.path.join(work, "submission_pre_br_top_h2o.csv"), index=False)
        tmp = sub_path + ".br_top_h2o_tmp"
        out.to_csv(tmp, index=False)
        assert pd.read_csv(tmp, dtype=str, keep_default_na=False).equals(out)
        os.replace(tmp, sub_path)
        audit["status"] = "applied"
    else:
        audit["status"] = "no_fire_unchanged"
    json.dump(audit, open(os.path.join(work, "br_top_h2o_audit.json"), "w"), indent=1)
    print("[br_top_h2o]", audit["status"], "fires", len(fires), flush=True)
    return audit


def _br_top_h2o_selftest():
    import pandas as pd
    sub = pd.DataFrame(dict(molecule_id=["a", "b", "c"], smiles=["N;CO;CCC", "CO;C;CCC", "N;CC;CCC"]))
    test = pd.DataFrame(dict(molecule_id=["a", "b", "c"], adduct=["[M-H2O+H]+", "[M-H2O+H]+", "[M+H]+"]))
    fires = _br_top_h2o_decisions(sub, test)
    assert [f["molecule_id"] for f in fires] == ["a"]
    out = _br_top_h2o_apply(sub, fires)
    assert list(out.smiles) == ["CO;N;CCC", "CO;C;CCC", "N;CC;CCC"]
    # Tied semantics and all untouched rows/multisets are checked by _apply; no double-water special case.
    test2 = pd.DataFrame(dict(molecule_id=["a"], adduct=["[M-2H2O+H]+"]))
    assert len(_br_top_h2o_decisions(sub, test2)) == 1
    print("br_top_h2o self-test passed")


if __name__ != "br_top_test":
    try:
        _br_top_h2o_run()
    except Exception:
        import traceback
        traceback.print_exc()
        # No write occurs before all decisions and output validation succeed: submission remains unchanged.
        if not bool(globals().get("IS_RERUN", False)):
            raise
