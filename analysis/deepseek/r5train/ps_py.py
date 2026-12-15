"""Print PID + command line for python processes (Windows, quote-free wmic)."""
import subprocess
import sys

CSV = subprocess.run(["wmic", "process", "get", "commandline,processid", "/format:csv"],
                     capture_output=True, text=True, errors="replace").stdout

needle = sys.argv[1] if len(sys.argv) > 1 else "python"
for line in CSV.splitlines():
    low = line.lower()
    if "python" in low and needle.lower() in low:
        print(line.strip()[:220])
