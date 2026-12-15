import psutil
for p in psutil.process_iter(["pid", "name", "cmdline", "cpu_times", "memory_info", "create_time"]):
    cmd = " ".join(p.info["cmdline"] or [])
    if "an_time_parts" in cmd or "python" in (p.info["name"] or "").lower():
        try:
            ct = p.info["cpu_times"]
            print(p.info["pid"], p.info["name"], round(ct.user + ct.system, 1), "s cpu",
                  round((p.info["memory_info"].rss or 0) / 2**20), "MB", cmd[:110])
        except Exception as e:
            print(e)
