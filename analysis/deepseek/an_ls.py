from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
for p in sorted(W.iterdir()):
    if p.name.startswith("out_v66"):
        print(p.name, "dir" if p.is_dir() else p.stat().st_size)
