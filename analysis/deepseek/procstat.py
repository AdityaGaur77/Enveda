import time

import psutil

pid = 24344
p = psutil.Process(pid)
p.cpu_percent(None)
time.sleep(3)
print("cpu %.1f%%  rss %.0f MB  status %s" % (p.cpu_percent(None), p.memory_info().rss / 2**20, p.status()))
try:
    print("open files", len(p.open_files()))
except Exception as e:
    print("open files err", e)
vm = psutil.virtual_memory()
print("avail %.1f GB" % (vm.available / 2**30))
