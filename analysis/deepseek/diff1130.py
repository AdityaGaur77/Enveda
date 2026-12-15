"""diff1130.py -- structural diff of the new public notebooks (ref_notebooks/new1130)
against ours (kaggle/a511-nist/casmi26-a511-nist.ipynb, public 0.511).

Same machinery as diff511.py, with two changes needed by this batch:
  * the 3 analysis notebooks (pablodiegoo_*, orel1986_*, bytetraveller_*) are skipped
  * byte-identical duplicates are collapsed: a notebook whose whole-file sha256 matches
    one already processed is listed as a COPY and not diffed again. Duplicates are
    detected on (a) whole-file sha256 and (b) the sha256 of the concatenated normalised
    code cells, which is what "same notebook, different output/exec counts" looks like.

Usage:  py -3.11 -I -X utf8 analysis/deepseek/diff1130.py
Writes: analysis/deepseek/diff1130_raw.txt
"""

import difflib
import glob
import hashlib
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OURS = os.path.join(ROOT, "kaggle", "a511-nist", "casmi26-a511-nist.ipynb")
REF_GLOB = os.path.join(ROOT, "ref_notebooks", "new1130", "*", "*.ipynb")
OUT = os.path.join(ROOT, "analysis", "deepseek", "diff1130_raw.txt")

SKIP_PREFIX = ("pablodiegoo_", "orel1986_", "bytetraveller_")
SIM_MIN = 0.5
DIFF_MAX = 160
CMP_CHARS = 3000
LINE_CAP = 200


def src_text(cell):
    s = cell.get("source", "")
    if isinstance(s, list):
        s = "".join(s)
    return s


def norm(s):
    lines = [ln.rstrip() for ln in s.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


def first_line(s):
    for ln in s.split("\n"):
        if ln.strip():
            return ln.strip()[:130]
    return ""


def load(path):
    with open(path, encoding="utf-8") as f:
        nb = json.load(f)
    cells = [{"idx": i, "type": c.get("cell_type", ""), "src": src_text(c)}
             for i, c in enumerate(nb.get("cells", []))]
    return nb, cells


def md_meta(cells):
    first = next((c["src"] for c in cells if c["type"] == "markdown" and c["src"].strip()), "")
    scores = []
    for m in re.finditer(r"(?<![\d.])(0\.\d{2,4})(?![\d])", first):
        v = m.group(1)
        if 0.40 <= float(v) <= 0.60 and v not in scores:
            scores.append(v)
    parents = []
    for m in re.finditer(r"kaggle\.com/(?:code|datasets)/([A-Za-z0-9_\-/]+)", first):
        u = m.group(1).rstrip(").,?")
        if u not in parents:
            parents.append(u)
    return first, scores, parents


def ratio(a, b):
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def best_match(n, our_cmp, topk=4):
    q = sorted((difflib.SequenceMatcher(None, n[:CMP_CHARS], t, autojunk=False).quick_ratio(),
                i, t) for i, t in our_cmp)[-topk:]
    best_i, best_r = None, 0.0
    for qr, i, t in reversed(q):
        r = ratio(n[:CMP_CHARS], t)
        if r > best_r:
            best_i, best_r = i, r
    return best_i, best_r


def short(ln, cap=LINE_CAP):
    return ln if len(ln) <= cap else ln[:cap] + " ...<%d chars>" % (len(ln) - cap)


def unified(a, b, label_a, label_b, cap=None):
    d = [short(x) for x in difflib.unified_diff(
        a.split("\n"), b.split("\n"), fromfile=label_a, tofile=label_b, lineterm="", n=2)]
    if cap and len(d) > cap:
        d = d[:cap] + ["... (%d more diff lines truncated)" % (len(d) - cap)]
    return d


def change_sig(a, b):
    added, removed = set(), set()
    for ln in difflib.unified_diff(a.split("\n"), b.split("\n"), lineterm="", n=0):
        if ln.startswith(("@@", "---", "+++")):
            continue
        t = ln[1:].strip()
        if not t or len(t) > 200:
            continue
        (added if ln.startswith("+") else removed).add(t)
    body = "\n".join(sorted(added)) + "\x00" + "\n".join(sorted(removed))
    return hashlib.sha1(body.encode("utf-8")).hexdigest()[:12], sorted(added), removed


KNOB_RE = re.compile(r"^([A-Z][A-Z0-9_]{2,})\s*(?::[^=\n]+)?=\s*(.+?)\s*$")
SUB_RE = re.compile(r"^([A-Z][A-Z0-9_]{2,})\[['\"]([^'\"]+)['\"]\]\s*=\s*(.+?)\s*$")


def knobs(src):
    out = {}
    for ln in src.split("\n"):
        if ln[:1] in (" ", "\t"):
            continue
        m = KNOB_RE.match(ln.rstrip())
        if m:
            out.setdefault(m.group(1), re.sub(r"\s+#.*$", "", m.group(2))[:140])
            continue
        m = SUB_RE.match(ln.rstrip())
        if m:
            out.setdefault("%s[%r]" % (m.group(1), m.group(2)), m.group(3)[:140])
    return out


def knob_lines(a, b):
    res = []
    for ln in difflib.unified_diff(a.split("\n"), b.split("\n"), lineterm="", n=0):
        if not ln or ln[0] not in "-+":
            continue
        t = ln[1:].strip()
        if not t or len(t) > 200:
            continue
        if KNOB_RE.match(ln[1:].rstrip()) or SUB_RE.match(ln[1:].rstrip()):
            res.append(ln[0] + " " + t[:170])
    return res


def freeze_hash(code_srcs):
    import base64
    import zlib
    whole = "\n".join(code_srcs)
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
    our_txt = "\n".join(s for _, _, s in ours)
    our_freeze, our_freeze_n = freeze_hash([c["src"] for c in our_cells if c["type"] == "code"])

    paths = sorted(p for p in glob.glob(REF_GLOB)
                   if not os.path.basename(os.path.dirname(p)).startswith(SKIP_PREFIX))

    lines = []
    w = lines.append
    w("# diff1130 raw output")
    w("# ours = kaggle/a511-nist/casmi26-a511-nist.ipynb (%d code cells, hidden bundle sha1:%s/%d)"
      % (len(ours), our_freeze, our_freeze_n))
    w("# cell index = 0-based index in the notebook's full cells array (code+markdown)")
    w("# refs = %d candidate notebooks under ref_notebooks/new1130 (analysis notebooks skipped)" % len(paths))
    w("")

    # ---------------------------------------------------------- duplicate detection
    w("=" * 100)
    w("IDENTITY / DUPLICATE CHECK")
    w("")
    w("%-58s %10s %12s %12s %6s %s" % ("notebook", "bytes", "sha256", "codesha", "cells", "verdict"))
    seen_file, seen_code = {}, {}
    uniq = []
    for path in paths:
        folder = os.path.basename(os.path.dirname(path))
        raw = open(path, "rb").read()
        _, cells = load(path)
        code = [c for c in cells if c["type"] == "code" and c["src"].strip()]
        fh = hashlib.sha256(raw).hexdigest()[:12]
        ch = hashlib.sha256("\n@@@\n".join(norm(c["src"]) for c in code).encode("utf-8")).hexdigest()[:12]
        verdict = "unique"
        if fh in seen_file:
            verdict = "COPY (byte-identical of %s)" % seen_file[fh]
        elif ch in seen_code:
            verdict = "COPY (same code cells as %s)" % seen_code[ch]
        else:
            seen_file[fh] = folder
            seen_code[ch] = folder
            uniq.append((path, folder, cells, code, fh, ch))
        w("%-58s %10d %12s %12s %6d %s" % (folder[:58], len(raw), fh, ch, len(code), verdict))
    w("")
    w("# unique notebooks to diff: %d" % len(uniq))
    for _, folder, _, _, _, _ in uniq:
        w("#   %s" % folder)
    w("")

    groups = {}

    for path, folder, cells, code, fh, ch in uniq:
        first_md, scores, parents = md_meta(cells)
        w("=" * 100)
        w("NOTEBOOK %s" % folder)
        w("  bytes=%d sha256=%s codesha=%s" % (os.path.getsize(path), fh, ch))
        w("  cells=%d total, %d code" % (len(cells), len(code)))
        w("  claimed scores in first md: %s" % (", ".join(scores) if scores else "(none)"))
        w("  parents named: %s" % (", ".join(parents) if parents else "(none)"))
        w("  first md line: %s" % first_line(first_md))
        fzh, fzn = freeze_hash([c["src"] for c in code])
        w("  hidden bundle: %s (%d cells) vs ours sha1:%s -> %s"
          % ("sha1:" + fzh if fzh else "absent", fzn, our_freeze,
             "identical" if fzh == our_freeze else "DIFFERENT"))
        w("")

        same = changed = new = 0
        for c in code:
            n = norm(c["src"])
            if n in our_by_norm:
                same += 1
                w("[%3d] SAME ours[%s]  %s" % (c["idx"], our_by_norm[n], first_line(n)))
                continue
            best_i, best_r = best_match(n, our_cmp)
            if best_r >= SIM_MIN:
                changed += 1
                w("[%3d] CHANGED r=%.3f vs ours[%d]  %s" % (c["idx"], best_r, best_i, first_line(n)))
                kl = knob_lines(our_src[best_i], n)
                if kl:
                    w("      KNOBS: " + " | ".join(kl[:20]))
                for dl in unified(our_src[best_i], n, "ours[%d]" % best_i, "ref[%d]" % c["idx"],
                                  cap=DIFF_MAX):
                    w("      " + dl)
                sig, added, removed = change_sig(our_src[best_i], n)
                key = ("CHANGED", sig)
            else:
                new += 1
                w("[%3d] NEW (best %.3f)  %s" % (c["idx"], best_r, first_line(n)))
                for i, ln in enumerate(n.split("\n")):
                    if i >= DIFF_MAX:
                        w("      ... (%d more lines)" % (len(n.split("\n")) - DIFF_MAX))
                        break
                    w("      | " + ln)
                sig = hashlib.sha1(n.encode("utf-8")).hexdigest()[:12]
                key = ("NEW", sig)
            g = groups.setdefault(key, {"kind": key[0], "nbs": [], "src": n, "nearest": best_i,
                                        "ratio": best_r})
            g["nbs"].append((folder, c["idx"]))
            w("")

        w("  summary: same=%d changed=%d new=%d" % (same, changed, new))
        ref_norms = set(norm(c["src"]) for c in code)
        missing = [(idx, first_line(s)) for idx, n, s in ours if n not in ref_norms]
        w("  our code cells NOT present here (%d):" % len(missing))
        for idx, fl in missing:
            w("    ours[%d] %s" % (idx, fl))
        w("")

    # ---------------------------------------------------------------- digest
    w("=" * 100)
    w("DIGEST: identical changes across notebooks")
    w("")
    for key, g in sorted(groups.items(), key=lambda kv: (-len(kv[1]["nbs"]), kv[0])):
        w("%s in %d notebook(s) nearest=ours[%s] r=%.3f  %s"
          % (g["kind"], len(g["nbs"]), g["nearest"], g["ratio"], first_line(g["src"])))
        w("   where: %s" % ", ".join("%s[%d]" % (f, i) for f, i in g["nbs"]))
        w("")

    # ---------------------------------------------------------------- knobs
    w("=" * 100)
    w("KNOB INVENTORY DIFF")
    w("")
    ourk = knobs(our_txt)
    for path, folder, cells, code, fh, ch in uniq:
        refk = knobs("\n".join(c["src"] for c in code))
        only = {k: v for k, v in refk.items() if k not in ourk}
        diff = {k: (ourk[k], v) for k, v in refk.items() if k in ourk and ourk[k] != v}
        w("--- %s" % folder)
        w("  knobs we do not have (%d):" % len(only))
        for k, v in sorted(only.items()):
            w("    %-34s = %s" % (k, v))
        w("  knobs with a different value (%d):" % len(diff))
        for k, (a, b) in sorted(diff.items()):
            w("    %-34s ours=%s   ref=%s" % (k, a, b))
        w("")

    # ---------------------------------------------------------------- feature matrix
    w("=" * 100)
    w("STAGE / FEATURE MATRIX")
    w("")
    per = {f: "\n".join(c["src"] for c in code) for _, f, _, code, _, _ in uniq}
    per["OURS"] = our_txt
    names = ["OURS"] + [f for _, f, _, _, _, _ in uniq]
    w("%-32s" % "feature" + "".join("%-10s" % n.split("_")[0][:9] for n in names))
    for label, rx in FEATURES:
        w("%-32s" % label + "".join("%-10s" % ("yes" if re.search(rx, per[n]) else "-") for n in names))
    w("")

    txt = "\n".join(lines) + "\n"
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(txt)
    print(txt[:6000])
    print("...")
    print("wrote %s (%d lines, %d bytes)" % (OUT, len(lines), len(txt)))


if __name__ == "__main__":
    main()
