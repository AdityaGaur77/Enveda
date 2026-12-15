"""Time the 4 scorers at K=300 with 1 and 3 spectra (reuses r5_bench_scorers logic)."""
import subprocess, sys
for k, n in [(300, 1), (300, 3)]:
    print("=== K=%d n_spec=%d" % (k, n), flush=True)
    r = subprocess.run([sys.executable, r"analysis/deepseek/r5_bench_scorers.py", str(k), "8", "--n_spec", str(n)],
                       cwd=r"C:/Users/adity/Downloads/Enveda", capture_output=True, text=True)
    print(r.stdout[-2000:]); print(r.stderr[-2000:])
