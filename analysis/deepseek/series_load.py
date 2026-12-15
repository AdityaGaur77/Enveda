import os, time, psutil

print("cpu_count", os.cpu_count(), "load", psutil.getloadavg() if hasattr(psutil, "getloadavg") else "n/a")
time.sleep(2)
print("cpu_percent", psutil.cpu_percent(interval=1, percpu=False))
for p in psutil.process_iter(["pid", "name", "cpu_percent"]):
    try:
        if p.info["name"] and "python" in p.info["name"].lower() and (p.info["cpu_percent"] or 0) > 5:
            print(p.info["pid"], round(p.info["cpu_percent"], 1))
    except Exception:
        pass
