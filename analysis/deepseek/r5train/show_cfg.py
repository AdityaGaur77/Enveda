import json
d = json.load(open(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\r5train\checkpoint_configs.json"))
if isinstance(d, dict):
    items = d.items()
else:
    items = [(str(i), x) for i, x in enumerate(d)]
for k, v in items:
    if not isinstance(v, dict):
        print(k, type(v)); continue
    print("=" * 70)
    print(k)
    for kk, vv in v.items():
        if kk == "cfg" and isinstance(vv, dict):
            print("  cfg:", json.dumps(vv, default=str)[:400])
        elif isinstance(vv, (int, float, str, type(None), bool)):
            print(" ", kk, "=", vv)
        elif isinstance(vv, dict):
            print(" ", kk, "=", json.dumps(vv, default=str)[:300])
        else:
            print(" ", kk, type(vv))
