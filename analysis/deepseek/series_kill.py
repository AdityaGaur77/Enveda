import psutil

targets = []
for p in psutil.process_iter(["pid", "cmdline"]):
    cl = " ".join(p.info["cmdline"] or [])
    if "series_tier_bench.py" in cl:
        targets.append(p.info["pid"])
print("killing", targets)
for pid in targets:
    try:
        proc = psutil.Process(pid)
        for ch in proc.children(recursive=True):
            try:
                ch.kill()
            except Exception:
                pass
        proc.kill()
    except Exception as e:
        print(pid, e)
