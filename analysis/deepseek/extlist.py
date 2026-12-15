from pathlib import Path

ext = Path(r"C:\Users\adity\Downloads\Enveda\ext")
for p in sorted(ext.iterdir()):
    if p.is_dir():
        print("DIR", p.name)
        for q in sorted(p.iterdir())[:20]:
            try:
                print("   ", q.name, q.stat().st_size)
            except Exception as e:
                print("   ", q.name, e)
    else:
        print("FILE", p.name, p.stat().st_size)
