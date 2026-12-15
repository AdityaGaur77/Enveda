import psutil

vm = psutil.virtual_memory()
print("total %.1f GB  available %.1f GB  used %.1f GB  percent %.0f"
      % (vm.total / 2**30, vm.available / 2**30, vm.used / 2**30, vm.percent))
rows = []
for p in psutil.process_iter(["pid", "name", "memory_info"]):
    try:
        rows.append((p.info["memory_info"].rss, p.info["pid"], p.info["name"]))
    except Exception:
        pass
rows.sort(reverse=True)
for rss, pid, name in rows[:12]:
    print("%7.0f MB  %6d  %s" % (rss / 2**20, pid, name))
