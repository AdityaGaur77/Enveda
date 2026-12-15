import time

import psutil

for p in psutil.process_iter(["pid", "name", "cmdline", "memory_info"]):
    if p.info["name"] != "python.exe":
        continue
    cl = " ".join(p.info["cmdline"] or [])
    if "analysis\\deepseek" not in cl:
        continue
    print(p.info["pid"], "rss %.0f MB" % (p.info["memory_info"].rss / 2**20), cl[-80:])
print("all python:", sum(1 for p in psutil.process_iter(["name"]) if p.info["name"] == "python.exe"),
      "avail %.1f GB" % (psutil.virtual_memory().available / 2**30))
