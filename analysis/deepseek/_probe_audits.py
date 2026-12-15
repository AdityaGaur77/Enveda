import json
import glob

for p in sorted(glob.glob("work/runlogs/*/*_audit.json")) + sorted(glob.glob("research/**/*_audit.json", recursive=True)):
    print("=" * 5, p)
    try:
        d = json.load(open(p, encoding="utf-8"))
        print(json.dumps(d, indent=1)[:1200])
    except Exception as e:
        print("ERR", e)
