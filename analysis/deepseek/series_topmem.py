import psutil

rows = []
for p in psutil.process_iter(["pid", "name", "cmdline", "memory_info"]):
    try:
        if p.info["name"] and "python" in p.info["name"].lower():
            rows.append((p.info["memory_info"].rss / 1e6, p.info["pid"],
                         " ".join(p.info["cmdline"] or [])[:110]))
    except Exception:
        pass
for r in sorted(rows, reverse=True)[:15]:
    print(round(r[0], 0), "MB", r[1], r[2])
vm = psutil.virtual_memory()
print("available GB", round(vm.available / 1e9, 2), "percent", vm.percent)
