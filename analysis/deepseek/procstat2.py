import time

import psutil

tot = 0
for p in psutil.process_iter(["pid", "name", "cmdline", "memory_info", "cpu_percent"]):
    if p.info["name"] != "python.exe":
        continue
    cl = " ".join(p.info["cmdline"] or [])
    if "presence2" not in cl:
        continue
    p.cpu_percent(None)
    time.sleep(2)
    print(p.info["pid"], "cpu %.0f%% rss %.0f MB" % (p.cpu_percent(None), p.info["memory_info"].rss / 2**20), cl[-60:])
    tot += 1
print("matching procs", tot, "avail %.1f GB" % (psutil.virtual_memory().available / 2**30))
