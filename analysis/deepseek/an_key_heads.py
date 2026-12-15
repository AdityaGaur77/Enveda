from pathlib import Path

p = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek")
for f in sorted(p.glob("an_*.md")):
    print("=====", f.name)
    print("\n".join(f.read_text(encoding="utf-8", errors="ignore").splitlines()[:10]))
