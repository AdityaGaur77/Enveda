import json, os

def peek(path, n=1):
    print("====", path)
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    if isinstance(d, dict):
        print("dict keys:", list(d.keys())[:30])
        for k in list(d.keys())[:2]:
            v = d[k]
            print(" key", repr(k), "type", type(v).__name__, "len", len(v) if hasattr(v,"__len__") else "")
            if isinstance(v, (list, dict)):
                s = json.dumps(v)[:1200]
                print("  sample:", s)
    elif isinstance(d, list):
        print("list len:", len(d))
        print(" first:", json.dumps(d[0])[:1500] if d else "empty")
    print()

for p in [
    "work/r1bench/bench_npc.json",
    "work/r1bench/scores_neural_best_validation_model_npc.json",
    "work/r1bench/scores_neural_control_npc.json",
    "work/r1bench/scores_neural_specbridge_msgym_aromatic_npc.json",
    "work/r1bench/scores_glacier_ftA_bench_npc.json",
    "work/r1bench/scores_glacier_stock_bench_npc.json",
]:
    try:
        peek(p)
    except Exception as e:
        print("ERR", p, type(e).__name__, e)
