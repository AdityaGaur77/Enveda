"""Confirm the rerun is byte-identical and report its wall clock."""
import json
from pathlib import Path

OUT = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work\anmain")
a = (OUT / "an_main_bench.prev.json").read_bytes()
b = (OUT / "an_main_bench.json").read_bytes()
print("json identical:", a == b, len(a), len(b))
txt = (OUT / "bench_stdout.txt").read_text(encoding="utf-8", errors="replace")
print("\n".join(txt.strip().splitlines()[-6:]))
