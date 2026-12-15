import io
p = r"analysis/deepseek/T12_MULTI.err"
with io.open(p, "r", encoding="utf-8", errors="replace") as f:
    for i, line in enumerate(f):
        if i >= 30:
            break
        print(line.rstrip()[:300])
