import pathlib, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
for p in sys.argv[1:]:
    t = pathlib.Path(p).read_text(encoding="utf-8")
    lines = t.splitlines()
    print(f"{p}: words={len(' '.join(lines).split())} lines={len(lines)} line1={lines[0][:40]!r}")
