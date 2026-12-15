import io
p = r"analysis/deepseek/T12_MULTI.err"
with io.open(p, "r", encoding="utf-8", errors="replace") as f:
    lines = f.readlines()
print("total lines:", len(lines))
for line in lines[-80:]:
    print(line.rstrip()[:400])
