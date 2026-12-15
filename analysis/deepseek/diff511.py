"""diff511.py -- structural diff of the public 0.511 notebooks against ours.

For every notebook in ref_notebooks/top511/<author>__<slug>/*.ipynb, compare its
CODE cells against the code cells of kaggle/a511-nist/casmi26-a511-nist.ipynb.

Classification per reference cell:
  SAME      source identical to one of our cells (line-trailing-ws and blank-edge normalised)
  CHANGED   otherwise, our most similar cell (difflib ratio on first 3000 chars) >= 0.5;
            unified diff to that cell, at most 40 lines
  NEW       nothing >= 0.5 similar

Ignored: cells that only draw figures or print tables (matplotlib / display / print-only,
and no file write of submission.csv).

Also: claimed LB score + the parent notebook named in the first markdown cell.

Three auxiliary sections, all derived from the same code cells, because the raw cell diff alone
cannot show what a cross-lineage notebook does differently:
  * DIGEST          identical changes grouped across notebooks (CHANGED cells by their added/removed
                    lines, NEW cells by source)
  * KNOB INVENTORY  top-level CONSTANT = value knobs a ref assigns that ours never assigns, and knobs
                    assigned a different value
  * STAGE MATRIX    which pipeline stage/feature tokens (VT, AXV, RR8, APRIOR, NPX, NPF, ...) each
                    notebook contains, plus the sha1 of every notebook's hidden FROZEN_B64 bundle

Usage:  py -3.11 -I -X utf8 analysis/deepseek/diff511.py
Writes: analysis/deepseek/diff511_raw.txt
"""

import difflib
import glob
import hashlib
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OURS = os.path.join(ROOT, "kaggle", "a511-nist", "casmi26-a511-nist.ipynb")
REF_GLOB = os.path.join(ROOT, "ref_notebooks", "top511", "*", "*.ipynb")
OUT = os.path.join(ROOT, "analysis", "deepseek", "diff511_raw.txt")

SIM_MIN = 0.5
DIFF_MAX = 40
CMP_CHARS = 3000

# ---------------------------------------------------------------- normalisation

def src_text(cell):
    s = cell.get("source", "")
    if isinstance(s, list):
        s = "".join(s)
    return s


def norm(s):
    """Line-trailing-whitespace and blank-edge normalised source."""
    lines = [ln.rstrip() for ln in s.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


def first_line(s):
    for ln in s.split("\n"):
        if ln.strip():
            return ln.strip()[:110]
    return ""


# ---------------------------------------------------------------- cell filtering

IO_MARKERS = (
    "to_csv", "submission.csv", "joblib.dump", "to_parquet", "pickle.dump",
    ".save(", "np.save", "open(", "write(",
)
FIG_MARKERS = (
    "plt.", "matplotlib", "seaborn", "sns.", "plotly", "go.figure", "px.",
    "fig,", "fig =", "fig=", "ax.", "subplots", "ipy.display", "display(",
    ".style", "imshow", "colorbar", "histplot", "barplot", "scatterplot",
)


def statements(src):
    """Rough statement list: non-empty, non-comment lines, ignoring indented bodies."""
    out = []
    for ln in src.split("\n"):
        t = ln.strip()
        if not t or t.startswith("#"):
            continue
        if ln[:1] in (" ", "\t") and not t.startswith(("print", "#")):
            # indented block: keep only if it is itself a display/print call
            pass
        out.append(t)
    return out


def is_figure_or_table_only(src):
    """True for cells that only draw figures / print tables and write no submission."""
    low = src.lower()
    if any(m in low for m in IO_MARKERS):
        return False
    has_fig = any(m in low for m in FIG_MARKERS)
    stmts = statements(src)
    if not stmts:
        return True
    # a cell whose every top-level statement is a print()/display() call
    top = [t for t in stmts if not t[:1].isspace()]
    all_print = bool(top) and all(
        t.startswith(("print(", "display(", "pprint(", "print (")) or t.endswith(("head()", "info()", "describe()", "shape", "tail()", "columns"))
        for t in top
    )
    # pure data-look cells: only df.head()/df.shape/df.columns style expressions
    expr_only = bool(top) and all(
        re.fullmatch(r"[A-Za-z_][\w\.\[\]'\"]*\.(head|tail|info|describe|shape|columns|dtypes|sample|nunique|value_counts)\(?.*\)?", t)
        for t in top
    )
    return has_fig or all_print or expr_only


# ---------------------------------------------------------------- notebook loading

def load(path):
    with open(path, encoding="utf-8") as f:
        nb = json.load(f)
    cells = []
    for i, c in enumerate(nb.get("cells", [])):
        cells.append({
            "idx": i,
            "type": c.get("cell_type", ""),
            "src": src_text(c),
        })
    return nb, cells


def md_meta(cells):
    """Claimed score(s) and parent notebook from the FIRST markdown cell."""
    first = next((c["src"] for c in cells if c["type"] == "markdown" and c["src"].strip()), "")
    scores = []
    for m in re.finditer(r"(?<![\d.])(0\.\d{2,4})(?![\d])", first):
        v = m.group(1)
        if 0.40 <= float(v) <= 0.60 and v not in scores:   # LB-shaped only, not scorer weights
            scores.append(v)
    parents = []
    for m in re.finditer(r"kaggle\.com/(?:code|datasets)/([A-Za-z0-9_\-/]+)", first):
        u = m.group(1).rstrip(").,?")
        if u not in parents:
            parents.append(u)
    return first, scores, parents


# ---------------------------------------------------------------- comparison

def ratio(a, b):
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def best_match(n, our_cmp, topk=4):
    """Most similar of our cells. quick_ratio (a char-multiset upper bound) prunes,
    then the real ratio is computed on the top-k survivors only."""
    q = sorted((difflib.SequenceMatcher(None, n[:CMP_CHARS], t, autojunk=False).quick_ratio(),
                i, t) for i, t in our_cmp)[-topk:]
    best_i, best_r = None, 0.0
    for qr, i, t in reversed(q):
        r = ratio(n[:CMP_CHARS], t)
        if r > best_r:
            best_i, best_r = i, r
    return best_i, best_r


LINE_CAP = 170


def short(ln, cap=LINE_CAP):
    """Base64 blobs and long literals otherwise swamp every diff."""
    return ln if len(ln) <= cap else ln[:cap] + " ...<%d chars>" % (len(ln) - cap)


def unified(a, b, label_a, label_b):
    d = [short(x) for x in difflib.unified_diff(
        a.split("\n"), b.split("\n"),
        fromfile=label_a, tofile=label_b, lineterm="", n=2,
    )]
    if len(d) > DIFF_MAX:
        d = d[:DIFF_MAX] + ["... (%d more diff lines truncated)" % (len(d) - DIFF_MAX)]
    return d


def change_sig(a, b):
    """Signature of *what changed* (added/removed lines), for cross-notebook grouping."""
    added, removed = set(), set()
    for ln in difflib.unified_diff(a.split("\n"), b.split("\n"), lineterm="", n=0):
        if ln.startswith("@@") or ln.startswith("---") or ln.startswith("+++"):
            continue
        t = ln[1:].strip()
        if not t or len(t) > 200:          # drop blobs: they never group
            continue
        (added if ln.startswith("+") else removed).add(t)
    body = "\n".join(sorted(added)) + "\x00" + "\n".join(sorted(removed))
    return hashlib.sha1(body.encode("utf-8")).hexdigest()[:12], sorted(added), removed


# ---------------------------------------------------------------- knob inventory

KNOB_RE = re.compile(r"^([A-Z][A-Z0-9_]{2,})\s*(?::[^=\n]+)?=\s*(.+?)\s*$")
SUB_RE = re.compile(r"^([A-Z][A-Z0-9_]{2,})\[['\"]([^'\"]+)['\"]\]\s*=\s*(.+?)\s*$")


def knobs(src):
    """name -> value string for top-level constant assignments (and DICT['key'] = v)."""
    out = {}
    for ln in src.split("\n"):
        if ln[:1] in (" ", "\t"):
            continue
        m = KNOB_RE.match(ln.rstrip())
        if m and not m.group(1) in ("",):
            val = re.sub(r"\s+#.*$", "", m.group(2))
            out.setdefault(m.group(1), val[:120])
            continue
        m = SUB_RE.match(ln.rstrip())
        if m:
            out.setdefault("%s[%r]" % (m.group(1), m.group(2)), m.group(3)[:120])
    return out


def knob_lines(a, b):
    """The -/+ lines in a cell diff that look like knob assignments."""
    res = []
    for ln in difflib.unified_diff(a.split("\n"), b.split("\n"), lineterm="", n=0):
        if not ln or ln[0] not in "-+":
            continue
        t = ln[1:].strip()
        if not t or len(t) > 200:
            continue
        if KNOB_RE.match(ln[1:].rstrip()) or SUB_RE.match(ln[1:].rstrip()):
            res.append(ln[0] + " " + t[:150])
    return res


# ---------------------------------------------------------------- hidden bundle

def freeze_hash(path_cells):
    """sha1 of every code cell in the notebook's FROZEN_B64 bundle (the pipeline hidden
    in a base64 blob for notebook size). Returns (hash, n_code_cells) or (None, 0)."""
    import base64
    import zlib
    whole = "\n".join(s for _, s in path_cells)
    m = re.search(r"FROZEN_B64\s*=\s*'([^']{200,})'", whole)
    candidates = [m.group(1)] if m else []
    candidates += re.findall(r"b64decode\('([^']{200,})'\)", whole)
    for b in candidates:
        try:
            raw = base64.b64decode(b + "=" * (-len(b) % 4))
        except Exception:
            continue
        for step in (raw, None):
            data = step
            if data is None:
                for wbits in (15, -15, 47, 31):
                    try:
                        data = zlib.decompress(raw, wbits)
                        break
                    except Exception:
                        data = None
                if data is None:
                    continue
            try:
                doc = json.loads(data)
            except Exception:
                continue
            cs = [norm("".join(c.get("source", ""))) for c in doc.get("cells", [])
                  if c.get("cell_type") == "code"]
            return hashlib.sha1("\n@@@\n".join(cs).encode("utf-8")).hexdigest()[:12], len(cs)
    return None, 0


# stage / feature presence probes: (label, regex)
FEATURES = [
    ("VT tier (virtual NPs)", r"VT_RULE|vt_core"),
    ("AXV adduct gate on VT", r"_AXV_MODE|_axv_merge"),
    ("RR8 learned isomer reranker", r"RR8_|_RR8_"),
    ("v8 mass rank-1 rule", r"MASS_LEAD"),
    ("N-1c network (base)", r"N1C_|_NNET_|n1c035"),
    ("N-1c D-L1 (train anchors)", r"DL1|D-L1"),
    ("APRIOR adduct prior", r"APRIOR_|aprior_audit"),
    ("UNIQ 1.1 uniqueness", r"UNIQ_|uniq_audit"),
    ("NPX NP-likeness", r"NPX_|npx_audit"),
    ("NPF NP-family prior", r"\bNPF\b"),
    ("E180X synthetic demotion", r"E180X_|e180x_audit"),
    ("P5 tail expansion", r"P5_TAIL|p5tail_audit"),
    ("FR 3-25 fragment reranker", r"FR325_|fr3to25_audit"),
    ("ExtLib band promotion", r"EXTLIB_TAU|apex_extlib_audit|EXTLIB_K"),
    ("dual-mode mass sync", r"DUAL_MODE|dualsync"),
    ("physical fragment check", r"parallax_physical"),
    ("provenance reranker", r"\bPROVENANCE\b"),
    ("NIST row filter (ours)", r"excluded_rows|EXTLIB_NIST_CLEAN = True"),
    ("InChIKey-14 dedup", r"K14|k14"),
    ("3rd VT scorer (v80 0.15)", r"OURS_BUNDLE', '/missing_ours_bundle"),
]


def main():
    _, our_cells = load(OURS)
    ours = [(c["idx"], norm(c["src"]), c["src"]) for c in our_cells
            if c["type"] == "code" and c["src"].strip()]
    our_by_norm = {}
    for idx, n, _ in ours:
        our_by_norm.setdefault(n, idx)
    our_cmp = [(idx, n[:CMP_CHARS]) for idx, n, _ in ours]
    our_src = {idx: s for idx, _, s in ours}

    refs = sorted(glob.glob(REF_GLOB))
    our_freeze, our_freeze_n = freeze_hash([(c["idx"], c["src"]) for c in our_cells if c["type"] == "code"])
    lines = []
    w = lines.append
    w("# diff511 raw output")
    w("# ours = kaggle/a511-nist/casmi26-a511-nist.ipynb")
    w("# cell index = 0-based index in the notebook's full cells array (code+markdown)")
    w("# refs = %d notebooks, ours = %d code cells" % (len(refs), len(ours)))
    w("# ours hidden bundle = sha1:%s (%d code cells)" % (our_freeze, our_freeze_n))
    w("")

    # (kind, key, ...) -> notebooks, for cross-notebook grouping of identical changes
    groups = {}
    per_nb = []

    for path in refs:
        nb, cells = load(path)
        rel = os.path.relpath(path, ROOT).replace("\\", "/")
        folder = os.path.basename(os.path.dirname(path))
        first_md, scores, parents = md_meta(cells)
        code = [c for c in cells if c["type"] == "code" and c["src"].strip()]
        skipped = [c for c in code if is_figure_or_table_only(c["src"])]
        live = [c for c in code if not is_figure_or_table_only(c["src"])]

        w("=" * 100)
        w("NOTEBOOK %s" % folder)
        w("  path      : %s" % rel)
        w("  cells     : %d total, %d code (%d figure/table-only ignored)"
          % (len(cells), len(code), len(skipped)))
        w("  claimed   : %s" % (", ".join(scores) if scores else "(none found in first md cell)"))
        w("  parent    : %s" % (", ".join(parents) if parents else "(none named)")
        )
        w("  first md  : %s" % first_line(first_md))
        fh, fn = freeze_hash([(c["idx"], c["src"]) for c in cells if c["type"] == "code"])
        w("  hidden    : FROZEN_B64 bundle %s (%d code cells), ours sha1:%s -> %s"
          % ("sha1:" + fh if fh else "absent", fn, our_freeze,
             "identical" if fh == our_freeze else "DIFFERENT"))
        w("")

        entry = {"folder": rel, "scores": scores, "parents": parents,
                 "same": 0, "changed": 0, "new": 0, "cells": []}

        for c in live:
            n = norm(c["src"])
            if n in our_by_norm:
                entry["same"] += 1
                entry["cells"].append(("SAME", c["idx"], our_by_norm[n], 1.0, "", n))
                continue
            best_i, best_r = best_match(n, our_cmp)
            if best_r >= SIM_MIN:
                entry["changed"] += 1
                kind, oidx = "CHANGED", best_i
            else:
                entry["changed"] += 0
                kind, oidx = "NEW", None
                entry["new"] += 1
            entry["cells"].append((kind, c["idx"], oidx, best_r, n, None))

            if kind == "CHANGED":
                sig, added, removed = change_sig(our_src[best_i], n)
                entry.setdefault("added", {})[c["idx"]] = added
            else:
                sig = hashlib.sha1(n.encode("utf-8")).hexdigest()[:12]
            key = (kind, sig)
            groups.setdefault(key, {"kind": kind, "nearest": best_i, "ratio": best_r,
                                    "src": n, "nbs": []})
            g = groups[key]
            g["nbs"].append((folder, c["idx"]))
            g.setdefault("segs", set()).add(sig)

        per_nb.append(entry)

        for kind, cidx, oidx, r, n, _ in entry["cells"]:
            if kind == "SAME":
                w("[%3d] SAME    ours[%s]  %s" % (cidx, oidx, first_line(n)))
                continue
            if kind == "CHANGED":
                w("[%3d] CHANGED r=%.3f vs ours[%d]  %s" % (cidx, r, oidx, first_line(n)))
                if oidx is not None:
                    kl = knob_lines(our_src[oidx], n)
                    if kl:
                        w("      KNOBS: " + " | ".join(kl[:14]))
                    for dl in unified(our_src[oidx], n, "ours[%d]" % oidx, "ref[%d]" % cidx):
                        w("      " + dl)
            else:
                w("[%3d] NEW     (best %.3f)  %s" % (cidx, r, first_line(n)))
                for i, ln in enumerate(n.split("\n")):
                    if i >= DIFF_MAX:
                        w("      ... (%d more lines truncated)" % (len(n.split("\n")) - DIFF_MAX))
                        break
                    w("      | " + ln)
            w("")

        w("  summary: same=%d changed=%d new=%d" % (entry["same"], entry["changed"], entry["new"]))
        w("")

        # unchanged-code check: which of our cells are absent here?
        ref_norms = set(norm(c["src"]) for c in code)
        missing = [(idx, first_line(s)) for idx, n, s in ours if n not in ref_norms]
        w("  our cells NOT present in this notebook (%d):" % len(missing))
        for idx, fl in missing:
            w("    ours[%d] %s" % (idx, fl))
        w("")

    # -------------------------------------------------------------- digest
    w("=" * 100)
    w("DIGEST: identical change appearing in >=2 notebooks")
    w("  (CHANGED cells group on their added/removed lines, NEW cells on their source)")
    w("")
    ordered = sorted(groups.items(), key=lambda kv: (-len(kv[1]["nbs"]), kv[1]["kind"], kv[0][1]))
    for key, g in ordered:
        if len(g["nbs"]) < 2:
            continue
        w("%s  in %d notebooks  nearest=ours[%s]  %s"
          % (g["kind"], len(g["nbs"]), g["nearest"], first_line(g["src"])))
        w("  where: %s" % ", ".join("%s[%d]" % (f.split("_")[0], i) for f, i in g["nbs"]))
        w("")
    singles = [g for k, g in ordered if len(g["nbs"]) == 1]
    w("DIGEST: %d changes unique to one notebook" % len(singles))
    for g in singles:
        f, i = g["nbs"][0]
        w("  %-7s %-45s [%3d] nearest=ours[%s]  %s"
          % (g["kind"], f.split("_")[0], i, g["nearest"], first_line(g["src"])))
    w("")

    # -------------------------------------------------------------- knob inventory
    w("=" * 100)
    w("KNOB INVENTORY DIFF (top-level CONSTANT = value, and DICT['key'] = value)")
    w("  knobs a ref notebook assigns that ours never assigns, plus knobs assigned a")
    w("  different value (value strings normalised only for whitespace).")
    w("")
    our_txt = "\n".join(s for _, _, s in ours)
    ourk = knobs(our_txt)
    for path in refs:
        nb, cells = load(path)
        folder = os.path.basename(os.path.dirname(path))
        ref_txt = "\n".join(c["src"] for c in cells if c["type"] == "code")
        refk = knobs(ref_txt)
        only = {k: v for k, v in refk.items() if k not in ourk}
        diff = {k: (ourk[k], v) for k, v in refk.items() if k in ourk and ourk[k] != v}
        w("--- %s" % folder)
        w("  knobs we do not have (%d):" % len(only))
        for k, v in sorted(only.items()):
            w("    %-32s = %s" % (k, v))
        w("  knobs with a different value (%d):" % len(diff))
        for k, (a, b) in sorted(diff.items()):
            w("    %-32s ours=%s   ref=%s" % (k, a, b))
        w("")

    # -------------------------------------------------------------- stage matrix
    w("=" * 100)
    w("STAGE / FEATURE MATRIX")
    w("  'yes' = token present in that notebook's code (visible cells + its FROZEN_B64 bundle)")
    w("")
    token_sets = {}
    all_tokens = set()
    per_nb_text = {}
    for path in refs:
        nb, cells = load(path)
        folder = os.path.basename(os.path.dirname(path))
        txt = "\n".join(c["src"] for c in cells if c["type"] == "code")
        per_nb_text[folder] = txt
        toks = set(re.findall(r"Stage\s*\d+[a-z]?", txt))
        toks |= set(re.findall(r"\b(?:ENABLE|USE|WITH)_[A-Z0-9_]+", txt))
        token_sets[folder] = toks
        all_tokens |= toks
    per_nb_text["OURS"] = our_txt
    our_tokens = set(re.findall(r"Stage\s*\d+[a-z]?", our_txt))
    our_tokens |= set(re.findall(r"\b(?:ENABLE|USE|WITH)_[A-Z0-9_]+", our_txt))
    token_sets["OURS"] = our_tokens
    names = sorted(token_sets)

    w("-- pipeline features")
    w("%-32s" % "feature" + "".join("%-9s" % n.split("_")[0][:8] for n in names))
    for label, rx in FEATURES:
        row = "%-32s" % label
        for n in names:
            row += "%-9s" % ("yes" if re.search(rx, per_nb_text[n]) else "-")
        w(row)
    w("")

    w("-- ENABLE_* switches and Stage N labels")
    w("%-32s" % "token" + "".join("%-9s" % n.split("_")[0][:8] for n in names))
    for t in sorted(all_tokens, key=lambda x: (x.startswith("Stage"), x)):
        row = "%-32s" % t
        for n in names:
            row += "%-9s" % ("yes" if t in token_sets[n] else "-")
        w(row)
    w("")


    txt = "\n".join(lines) + "\n"
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(txt)
    print(txt[:4000])
    print("...")
    print("wrote %s (%d lines)" % (OUT, len(lines)))
    for e in per_nb:
        print("%-70s same=%2d changed=%2d new=%2d  claimed=%s"
              % (e["folder"], e["same"], e["changed"], e["new"], ",".join(e["scores"])))


if __name__ == "__main__":
    main()
