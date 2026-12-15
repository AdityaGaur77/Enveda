"""Build the V11-TNP board probe = kaggle/p531r2b with ONE change in the e160 cell (the zlib/b64-encoded cell that
holds _E160_CELL35_Z): both V11 seeds are replaced by the fine-tuned pair, so V11-TNP feeds the e160 fusion (same weights)
AND the r2b rank-2 swap votes (cell 41 reads _v11_out). Kit import path still comes from the jnliang V11 dataset.
Fail-open: if the fine-tuned files are not mounted, the cell runs exactly as r2b (audit 'v11_tnp' = None, so check the log).

python research/r1213/ft/patch_r2b_v11tnp.py   ->  research/r1213/ft/p531tnp/{casmi26-p531tnp.ipynb, kernel-metadata.json}
(main moves the folder to kaggle/p531tnp after the training kernel ditygr/casmi26-ft-v11tnp has finished)."""
import base64, json, zlib
from pathlib import Path

R = Path(__file__).resolve().parents[3]
SRC = R / "kaggle/p531r2b"
DST = Path(__file__).resolve().parent / "p531tnp"
ANCHOR = "        _v11_ckpts = [(_v11_cv_hits[0], 0.60), (_v11_fn_hits[0], 0.40)] if _v11_fn_hits else [(_v11_cv_hits[0], 1.0)]\n"
INSERT = (
    "        _tnp_cv = sorted(_ig_glob.glob('/kaggle/input/**/best_validation_v11tnp.pt', recursive=True))\n"
    "        _tnp_fn = sorted(_ig_glob.glob('/kaggle/input/**/final_v11tnp.pt', recursive=True))\n"
    "        if _tnp_cv:  # V11-TNP (research/r1213/ft): same 0.60/0.40 blend, fine-tuned seeds\n"
    "            _v11_ckpts = [(_tnp_cv[0], 0.60), ((_tnp_fn or _v11_fn_hits or _tnp_cv)[0], 0.40)]\n"
    "        _audit['v11_tnp'] = [str(_p) for _p, _ in _v11_ckpts] if _tnp_cv else None\n"
    "        print('[v11tnp]', _audit['v11_tnp'], flush=True)\n"
)


def main():
    nbp = next(SRC.glob("*.ipynb"))
    nb = json.loads(nbp.read_text(encoding="utf-8"))
    hits = [i for i, c in enumerate(nb["cells"]) if "_E160_CELL35_Z = '" in "".join(c["source"])]
    assert len(hits) == 1, hits
    c = nb["cells"][hits[0]]
    src = "".join(c["source"])
    pre, rest = src.split("_E160_CELL35_Z = '", 1)
    blob, post = rest.split("'", 1)
    code = zlib.decompress(base64.b64decode(blob)).decode("utf-8")
    assert code.count(ANCHOR) == 1, "anchor line not found exactly once"
    new = code.replace(ANCHOR, ANCHOR + INSERT)
    compile(new, "e160_patched", "exec")
    blob2 = base64.b64encode(zlib.compress(new.encode("utf-8"), 9)).decode("ascii")
    assert zlib.decompress(base64.b64decode(blob2)).decode("utf-8") == new
    c["source"] = (pre + "_E160_CELL35_Z = '" + blob2 + "'" + post).splitlines(keepends=True)
    for cc in nb["cells"]:
        if cc.get("cell_type") == "code":
            cc["outputs"] = []; cc["execution_count"] = None
    DST.mkdir(exist_ok=True)
    out = DST / "casmi26-p531tnp.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    md = json.loads((SRC / "kernel-metadata.json").read_text())
    md.pop("id_no", None)
    md.update(id="ditygr/casmi26-p531tnp", title="casmi26-p531tnp", code_file=out.name)
    md["kernel_sources"] = md.get("kernel_sources", []) + ["ditygr/casmi26-ft-v11tnp"]
    (DST / "kernel-metadata.json").write_text(json.dumps(md, indent=1))
    print("patched cell", hits[0], "| notebook", out.stat().st_size, "bytes | kernel_sources", md["kernel_sources"],
          "| machine", md.get("machine_shape"))
    assert out.stat().st_size < 1_048_000, "over the ~1 MB push limit"


if __name__ == "__main__":
    main()
