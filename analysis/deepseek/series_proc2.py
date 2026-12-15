print("hello")
import psutil
print("psutil", psutil.__version__)
for p in psutil.process_iter(["pid", "name", "cmdline"]):
    if p.info["name"] and "python" in p.info["name"].lower():
        print(p.info["pid"], " ".join(p.info["cmdline"] or [])[:160])
