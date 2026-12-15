import psutil

for p in psutil.process_iter(["pid", "name", "cmdline", "create_time", "memory_info"]):
    if p.info["name"] and "python" in p.info["name"].lower():
        try:
            print(p.info["pid"], p.info["create_time"], (p.info["cmdline"] or [])[:4])
        except Exception as e:
            print(p.info["pid"], "err", e)
