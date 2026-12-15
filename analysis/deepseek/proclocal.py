import time

import psutil

for p in psutil.process_iter(["pid", "name", "cmdline", "memory_info", "create_time"]):
    if p.info["name"] != "python.exe":
        continue
    cl = " ".join(p.info["cmdline"] or [])
    if "analog_local_test" not in cl:
        continue
    p.cpu_percent(None)
    time.sleep(3)
    print("pid", p.info["pid"], "cpu %.0f%%" % p.cpu_percent(None),
          "rss %.0f MB" % (p.info["memory_info"].rss / 2**20),
          "elapsed %.0f s" % (time.time() - p.info["create_time"]),
          "threads", p.num_threads())
print("avail %.1f GB" % (psutil.virtual_memory().available / 2**30))
