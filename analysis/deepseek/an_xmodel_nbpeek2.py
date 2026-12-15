"""What does the p5tail Engine-1 rerun cell (20) save, and what does the ICEGL cell (29) read?"""
import json
import re

nb = json.load(open(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\casmi26-p514-kz.analog.ipynb",
                    encoding="utf-8"))
for idx in (20, 27, 29):
    src = "".join(nb["cells"][idx]["source"])
    print(f"===== cell {idx} ({len(src)} chars) =====")
    for pat in (r"^\s*(?:[A-Za-z_]*\.)?(?:json\.dump|to_csv|to_parquet|open\(.*'w'|shutil\.copy|write_text).*$",
                r"^ENG1|^P5|^_P5|ENG1_LIST|eng1|v_rank|rank_rows|DUMP_ROWS",
                r"^def [A-Za-z_]+\(", r"^class [A-Za-z_]+"):
        for m in re.findall(pat, src, re.M):
            print("  ", m[:110])
