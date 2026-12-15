import json
from pathlib import Path
p = Path(r"C:\Users\adity\Downloads\Enveda\kaggle\p514-analog\casmi26-p514-analog.ipynb")
nb = json.loads(p.read_text(encoding="utf-8"))
s = "".join(nb["cells"][17]["source"])
Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work\an_nnet_cell2.py").write_text(s, encoding="utf-8")
for key in ("def load_library", "def library_raw_edges", "def build_spectra"):
    i = s.find(key)
    print("=" * 40, key, i)
    print(s[i:i + 2600])
