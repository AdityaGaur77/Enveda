"""Diff the six fusion cells against each other (code only)."""
import difflib
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\p514\work")
BASE = ("casmi26-0-514-what-moved-the-board-78-arms", "c25.py")
OTHERS = [("casmi26-exp365-parent512-icegl065-r1lock", "c32.py"),
          ("casmi26-exp367-0514-top40-lam06", "c26.py"),
          ("casmi26-exp369-0514-nlcr1-gl065", "c26.py"),
          ("casmi-e120-verbatim-aditya-0514-icegl", "c25.py")]

b = (W / BASE[0] / BASE[1]).read_text(encoding="utf-8").splitlines()
for name, cell in OTHERS:
    o = (W / name / cell).read_text(encoding="utf-8").splitlines()
    d = list(difflib.unified_diff(b, o, "78arms", name.split("-")[1], lineterm="", n=1))
    print("=" * 90)
    print(name, "|", len(o), "lines |", "identical" if not d else f"{len(d)} diff lines")
    for ln in d:
        print("  " + ln)
