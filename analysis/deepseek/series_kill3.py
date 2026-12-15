import psutil

pat = "series_dbg.py"
for p in psutil.process_iter(["pid", "cmdline"]):
    cl = " ".join(p.info["cmdline"] or [])
    if pat in cl:
        print("kill", p.info["pid"])
        try:
            proc = psutil.Process(p.info["pid"])
            for ch in proc.children(recursive=True):
                ch.kill()
            proc.kill()
        except Exception as e:
            print(e)
