import pathlib

p = pathlib.Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\absent_all.py")
lines = p.read_text(encoding="utf-8").splitlines()
out = []
for ln in lines:
    if ln.startswith('print(f"  spearman(rank_blend, window rows)'):
        out.append('Dm = D.merge(Dw[["key", "n_rows"]], on="key", how="left")')
        out.append('for c in ("rank_pop", "rank_model", "rank_blend"):')
        out.append('    print(f"  spearman({c}, window rows) = "')
        out.append('          f"{float(Dm[[c, \'n_rows\']].corr(method=\'spearman\').iloc[0, 1]):.3f}")')
        continue
    out.append(ln)
p.write_text("\n".join(out) + "\n", encoding="utf-8")
print("patched", len(out))
