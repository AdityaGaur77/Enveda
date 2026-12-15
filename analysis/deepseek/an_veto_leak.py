"""AN-VETO leak audit: does any candidate row equal the query itself?"""
import json
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")

for nm, self_key in (("an_veto_a_warm.json", "key"), ("an_veto_a_cold.json", "key"),
                     ("an_veto_b_warm.json", "key")):
    d = json.loads((W / nm).read_text(encoding="utf-8"))
    rows = d["rows"]
    with_c = [r for r in rows if r.get("cands")]
    # A: cands entries have key/smiles; B: metric
    hits = []
    for r in with_c:
        q = str(r["key"])
        for c in r["cands"]:
            ck = str(c.get("metric", c.get("key")))
            if ck == q:
                hits.append((q, ck))
    first = [(str(r["key"]), str(r["cands"][0].get("metric", r["cands"][0].get("key"))))
             for r in with_c
             if str(r["cands"][0].get("metric", r["cands"][0].get("key"))) == str(r["key"])]
    print(f"{nm}: rows {len(rows)} with cands {len(with_c)}  "
          f"self-in-cands {len(hits)}  self-at-cand0 {len(first)}")
    if hits:
        print("   e.g.", hits[:5])
