# AN_LBMAP step 1: inventory candidate submission files on disk
import hashlib, os, sys, csv, io

ROOT = r"C:\Users\adity\Downloads\Enveda"

def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

cands = []
for dirpath, dirnames, filenames in os.walk(ROOT):
    dirnames[:] = [d for d in dirnames if d not in {".git", "node_modules", "__pycache__", "gl_work", "gl_work_b", "gl_work_blind", "ice_site", "eng"}]
    for fn in filenames:
        if fn.lower().startswith("submission") and fn.lower().endswith(".csv"):
            cands.append(os.path.join(dirpath, fn))

# keep the plausible ones: 400 rows x 2 cols
rows = []
for p in sorted(cands):
    try:
        with open(p, "r", encoding="utf-8", errors="replace", newline="") as f:
            r = list(csv.reader(f))
        hdr = r[0] if r else []
        n = len(r) - 1
        ncols = len(hdr)
        # sample first data row, truncated
        s0 = (r[1][0] if n > 0 and r[1] else "")
        s1 = (r[1][1][:60] if n > 0 and len(r[1]) > 1 else "")
        rows.append((os.path.relpath(p, ROOT), n, ncols, hdr, s0, s1, md5(p), os.path.getsize(p), os.path.getmtime(p)))
    except Exception as e:
        rows.append((os.path.relpath(p, ROOT), "ERR", str(e)[:40], "", "", "", "", 0, 0))

import time
out = io.StringIO()
for rel, n, ncols, hdr, s0, s1, h, size, mt in rows:
    ts = time.strftime("%Y-%m-%d", time.localtime(mt)) if isinstance(mt, float) else ""
    out.write(f"{rel}\trows={n}\tcols={ncols}\thdr={hdr}\tfirst={s0}|{s1}\tmd5={h}\t{size}B\t{ts}\n")
sys.stdout.reconfigure(encoding="utf-8")
print(out.getvalue())
