import json
from pathlib import Path

for rel in (
    "analysis/deepseek/p524_kaggle_out/eng_lists.json",
    "kaggle/nn480-ctrl/out/eng_lists.json",
):
    path = Path(__file__).resolve().parents[2] / rel
    if not path.is_file():
        print(rel, "missing")
        continue
    data = json.loads(path.read_text(encoding="utf-8"))
    lengths = [len(v.get("smiles", [])) for v in data.values()]
    print(rel, "lists", len(data), "candidate_rows", sum(lengths), "lengths", {n: lengths.count(n) for n in sorted(set(lengths))})
