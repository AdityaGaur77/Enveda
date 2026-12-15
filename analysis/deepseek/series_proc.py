import psutil, time

for p in psutil.process_iter(["pid", "name", "cmdline", "memory_info", "cpu_times", "status"]):
    cl = p.info["cmdline"] or []
    if any("series_tier_bench" in str(x) for x in cl):
        print(p.info["pid"], p.info["status"], round(p.info["memory_info"].rss / 1e6, 1), "MB",
              "cpu_s", round(sum(p.info["cpu_times"][:2]), 1))
for ch in psutil.Process(24804).children(recursive=True) if psutil.pid_exists(24804) else []:
    try:
        print("child", ch.pid, ch.status(), round(ch.memory_info().rss / 1e6, 1), "MB",
              round(sum(ch.cpu_times()[:2]), 1))
    except Exception:
        pass
